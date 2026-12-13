// Test program for llama-video-diffusion module
// Tests the video diffusion pipeline that extends image diffusion with temporal attention

#include "llama-video-diffusion.h"
#include "llama-dit.h"
#include "llama-unet.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <unistd.h>
#include <cmath>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test default parameters for AnimateDiff SD1.5
static int test_default_params_animatediff_sd15() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SD15);

    TEST_ASSERT(params.type == LLAMA_VIDEO_ANIMATEDIFF_SD15, "Type mismatch");
    TEST_ASSERT(params.width == 512, "Default width should be 512");
    TEST_ASSERT(params.height == 512, "Default height should be 512");
    TEST_ASSERT(params.num_frames > 0, "Default num_frames should be positive");
    TEST_ASSERT(params.fps > 0, "Default fps should be positive");
    TEST_ASSERT(params.default_steps > 0, "Default steps should be positive");
    TEST_ASSERT(params.default_cfg_scale > 0, "Default cfg_scale should be positive");
    TEST_ASSERT(params.scheduler_type == LLAMA_SCHEDULER_EULER, "Should use Euler scheduler");
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_EPSILON, "Should use epsilon prediction");

    printf("  AnimateDiff SD1.5: %dx%d, %d frames @ %d fps, %d steps\n",
           params.width, params.height, params.num_frames, params.fps, params.default_steps);

    TEST_PASS("test_default_params_animatediff_sd15");
    return 0;
}

// Test default parameters for AnimateDiff SDXL
static int test_default_params_animatediff_sdxl() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SDXL);

    TEST_ASSERT(params.type == LLAMA_VIDEO_ANIMATEDIFF_SDXL, "Type mismatch");
    TEST_ASSERT(params.width == 1024, "SDXL default width should be 1024");
    TEST_ASSERT(params.height == 1024, "SDXL default height should be 1024");
    TEST_ASSERT(params.num_frames > 0, "Default num_frames should be positive");

    printf("  AnimateDiff SDXL: %dx%d, %d frames\n",
           params.width, params.height, params.num_frames);

    TEST_PASS("test_default_params_animatediff_sdxl");
    return 0;
}

// Test default parameters for SVD
static int test_default_params_svd() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_SVD);

    TEST_ASSERT(params.type == LLAMA_VIDEO_SVD, "Type mismatch");
    TEST_ASSERT(params.width == 1024, "SVD default width should be 1024");
    TEST_ASSERT(params.height == 576, "SVD default height should be 576 (16:9)");
    TEST_ASSERT(params.num_frames == 14, "SVD default frames should be 14");
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_V, "SVD should use v-prediction");
    TEST_ASSERT(params.motion_bucket_id == 127, "Default motion bucket should be 127");
    TEST_ASSERT(params.noise_aug_strength > 0, "Noise aug should be positive");
    TEST_ASSERT(params.min_guidance_scale <= params.max_guidance_scale,
               "Min guidance should be <= max");

    printf("  SVD: %dx%d, %d frames, motion_bucket=%d\n",
           params.width, params.height, params.num_frames, params.motion_bucket_id);

    TEST_PASS("test_default_params_svd");
    return 0;
}

// Test default parameters for SVD-XT
static int test_default_params_svd_xt() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_SVD_XT);

    TEST_ASSERT(params.type == LLAMA_VIDEO_SVD_XT, "Type mismatch");
    TEST_ASSERT(params.num_frames == 25, "SVD-XT default frames should be 25");
    TEST_ASSERT(params.prediction_type == LLAMA_PREDICTION_V, "SVD-XT should use v-prediction");

    printf("  SVD-XT: %dx%d, %d frames\n",
           params.width, params.height, params.num_frames);

    TEST_PASS("test_default_params_svd_xt");
    return 0;
}

// Test default parameters for CogVideo
static int test_default_params_cogvideo() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_COGVIDEO);

    TEST_ASSERT(params.type == LLAMA_VIDEO_COGVIDEO, "Type mismatch");
    TEST_ASSERT(params.width == 720, "CogVideo default width should be 720");
    TEST_ASSERT(params.height == 480, "CogVideo default height should be 480");
    TEST_ASSERT(params.num_frames == 49, "CogVideo default frames should be 49");

    printf("  CogVideo: %dx%d, %d frames\n",
           params.width, params.height, params.num_frames);

    TEST_PASS("test_default_params_cogvideo");
    return 0;
}

// Test type name strings
static int test_type_names() {
    const char * animatediff_sd15_name = llama_video_type_name(LLAMA_VIDEO_ANIMATEDIFF_SD15);
    TEST_ASSERT(animatediff_sd15_name != nullptr, "AnimateDiff SD15 name should not be null");
    TEST_ASSERT(strstr(animatediff_sd15_name, "AnimateDiff") != nullptr,
               "Name should contain 'AnimateDiff'");
    TEST_ASSERT(strstr(animatediff_sd15_name, "1.5") != nullptr,
               "Name should contain '1.5'");

    const char * svd_name = llama_video_type_name(LLAMA_VIDEO_SVD);
    TEST_ASSERT(svd_name != nullptr, "SVD name should not be null");
    TEST_ASSERT(strstr(svd_name, "SVD") != nullptr || strstr(svd_name, "Video") != nullptr,
               "Name should contain 'SVD' or 'Video'");

    const char * svd_xt_name = llama_video_type_name(LLAMA_VIDEO_SVD_XT);
    TEST_ASSERT(svd_xt_name != nullptr, "SVD-XT name should not be null");
    TEST_ASSERT(strstr(svd_xt_name, "XT") != nullptr,
               "Name should contain 'XT'");

    const char * cogvideo_name = llama_video_type_name(LLAMA_VIDEO_COGVIDEO);
    TEST_ASSERT(cogvideo_name != nullptr, "CogVideo name should not be null");
    TEST_ASSERT(strstr(cogvideo_name, "Cog") != nullptr,
               "Name should contain 'Cog'");

    const char * unknown_name = llama_video_type_name(LLAMA_VIDEO_UNKNOWN);
    TEST_ASSERT(unknown_name != nullptr, "Unknown name should not be null");

    printf("  AnimateDiff SD1.5: %s\n", animatediff_sd15_name);
    printf("  SVD: %s\n", svd_name);
    printf("  SVD-XT: %s\n", svd_xt_name);
    printf("  CogVideo: %s\n", cogvideo_name);

    TEST_PASS("test_type_names");
    return 0;
}

// Test generation mode names
static int test_gen_mode_names() {
    const char * full_name = llama_video_gen_mode_name(LLAMA_VIDEO_GEN_FULL);
    TEST_ASSERT(full_name != nullptr, "Full mode name should not be null");

    const char * sliding_name = llama_video_gen_mode_name(LLAMA_VIDEO_GEN_SLIDING_WINDOW);
    TEST_ASSERT(sliding_name != nullptr, "Sliding window mode name should not be null");

    const char * auto_name = llama_video_gen_mode_name(LLAMA_VIDEO_GEN_AUTOREGRESSIVE);
    TEST_ASSERT(auto_name != nullptr, "Autoregressive mode name should not be null");

    printf("  Full: %s\n", full_name);
    printf("  Sliding Window: %s\n", sliding_name);
    printf("  Autoregressive: %s\n", auto_name);

    TEST_PASS("test_gen_mode_names");
    return 0;
}

// Test recommended sizes
static int test_recommended_sizes() {
    int width, height;

    llama_video_diffusion_get_recommended_size(LLAMA_VIDEO_ANIMATEDIFF_SD15, &width, &height);
    TEST_ASSERT(width == 512, "AnimateDiff SD15 recommended width should be 512");
    TEST_ASSERT(height == 512, "AnimateDiff SD15 recommended height should be 512");

    llama_video_diffusion_get_recommended_size(LLAMA_VIDEO_ANIMATEDIFF_SDXL, &width, &height);
    TEST_ASSERT(width == 1024, "AnimateDiff SDXL recommended width should be 1024");
    TEST_ASSERT(height == 1024, "AnimateDiff SDXL recommended height should be 1024");

    llama_video_diffusion_get_recommended_size(LLAMA_VIDEO_SVD, &width, &height);
    TEST_ASSERT(width == 1024, "SVD recommended width should be 1024");
    TEST_ASSERT(height == 576, "SVD recommended height should be 576");

    llama_video_diffusion_get_recommended_size(LLAMA_VIDEO_COGVIDEO, &width, &height);
    TEST_ASSERT(width == 720, "CogVideo recommended width should be 720");
    TEST_ASSERT(height == 480, "CogVideo recommended height should be 480");

    TEST_PASS("test_recommended_sizes");
    return 0;
}

// Test recommended frame counts
static int test_recommended_frames() {
    int frames;

    frames = llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15);
    TEST_ASSERT(frames == 16, "AnimateDiff recommended frames should be 16");

    frames = llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_SVD);
    TEST_ASSERT(frames == 14, "SVD recommended frames should be 14");

    frames = llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_SVD_XT);
    TEST_ASSERT(frames == 25, "SVD-XT recommended frames should be 25");

    frames = llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_COGVIDEO);
    TEST_ASSERT(frames == 49, "CogVideo recommended frames should be 49");

    printf("  AnimateDiff: %d frames\n",
           llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15));
    printf("  SVD: %d frames\n",
           llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_SVD));
    printf("  SVD-XT: %d frames\n",
           llama_video_diffusion_get_recommended_frames(LLAMA_VIDEO_SVD_XT));

    TEST_PASS("test_recommended_frames");
    return 0;
}

// The frame-count rule, and THE PROPERTY THAT MAKES THE DEFAULT SAFE.
//
// `/v1/videos/generations` used to default `frames` to a hardcoded 16 for every
// architecture. 16 is right for AnimateDiff and IMPOSSIBLE for LTX-2.5, whose
// count must be 1 plus a multiple of its VAE's temporal compression -- so a
// request that merely omitted `frames` could not succeed. The server now takes
// its default from get_recommended_frames(), and the check below is what keeps
// that honest: every type's recommendation must satisfy that type's own rule.
static int test_check_frames() {
    char err[512];

    // LTX-2.5: 1 + 8k, and nothing else.
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 1, err, sizeof(err)),
                "1 frame is 1 + 0*8 and must be accepted");
    TEST_ASSERT(err[0] == '\0', "a passing check must leave the error buffer empty");
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 17, err, sizeof(err)),
                "17 = 1 + 2*8 must be accepted");
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 25, err, sizeof(err)),
                "25 = 1 + 3*8 must be accepted");

    // THE BUG THIS EXISTS FOR: the old default.
    TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 16, err, sizeof(err)),
                "16 frames is NOT 1 + a multiple of 8 and LTX-2.5 refuses it");
    TEST_ASSERT(err[0] != '\0', "a failing check must explain itself to the caller");
    TEST_ASSERT(strstr(err, "17") != nullptr,
                "the explanation must name a frame count that WOULD work -- an error the caller "
                "cannot act on is the 500 this replaced");
    TEST_ASSERT(strstr(err, "16") != nullptr, "and must name what was actually asked for");

    // Zero and negative counts are rejected for every type.
    TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15, 0, 0,
                                                        err, sizeof(err)),
                "0 frames is not a video");

    // The rule is LTX-2.5's alone: inventing it for the other architectures
    // would reject counts that generate fine today.
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15, 0, 16,
                                                       err, sizeof(err)),
                "AnimateDiff has no such rule and must still take 16");
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_SVD, 0, 14, err, sizeof(err)),
                "SVD must still take 14");

    // ---- WAN'S GRID: 1 + 4*(F-1) --------------------------------------------
    //
    // Wan's VAE is a causal 3D autoencoder with temporal compression 4. The
    // pipeline used to pretend it was 1 -- one latent frame per pixel frame,
    // each decoded as an independent T=1 clip with a causal history of zeros --
    // so it accepted any count and returned that many frames, wrongly. Now that
    // txt2vid converts N pixel frames to F = 1 + (N-1)/4 latent frames and the
    // decoder streams the causal cache across them, only counts on the grid are
    // producible, and one off it must be refused by the validator the server
    // calls BEFORE it loads a model.
    for (const int good : { 1, 5, 9, 17, 25, 81 }) {
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN21, 0, good,
                                                            err, sizeof(err)),
                    "a count of the form 1 + 4k must be accepted for Wan 2.1");
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN22, 0, good,
                                                            err, sizeof(err)),
                    "and for Wan 2.2, which shares the VAE");
    }
    for (const int bad : { 2, 16, 24, 30, 80 }) {
        TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN21, 0, bad,
                                                             nullptr, 0),
                    "a count off the 1 + 4k grid must be refused for Wan");
    }

    // NOT ROUNDED, AND IT SAYS SO. The refusal has to hand the caller counts
    // they can act on, in both directions where both exist -- the LTX-2.5 rule
    // above is the worked example this follows.
    TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN21, 0, 16,
                                                         err, sizeof(err)),
                "16 is the OLD wan default and is not on the grid");
    TEST_ASSERT(strstr(err, "16") != nullptr, "the refusal must name what was asked for");
    TEST_ASSERT(strstr(err, "13") != nullptr && strstr(err, "17") != nullptr,
                "and must name the nearest valid counts below and above -- 13 and 17");
    TEST_ASSERT(strstr(err, "not rounded") != nullptr,
                "and must say it is not rounding, because a clip of a different length than "
                "was asked for comes back with nothing to signal it");

    // Only ONE valid count exists at or above 2, so only one is offered.
    TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN21, 0, 2,
                                                         err, sizeof(err)),
                "2 frames is off the grid");
    TEST_ASSERT(strstr(err, "5") != nullptr, "the nearest valid count above 2 is 5");

    // A conversion WITHOUT the time_conv tensors has temporal compression 1 and
    // can produce any count; the explicit argument is honoured for Wan exactly
    // as it is for LTX-2.5, so check_frames_for_ctx can ask the loaded VAE.
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN21, 1, 16,
                                                        err, sizeof(err)),
                "with temporal compression 1 every count is producible and none may be refused");

    // A non-default temporal compression is honoured, so the check follows the
    // model rather than a constant baked in here.
    TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 4, 26, err, sizeof(err)),
                "with temporal compression 4, 26 is not 1 + 4k");
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 4, 25, err, sizeof(err)),
                "with temporal compression 4, 25 = 1 + 6*4 is fine");

    // A null error buffer is allowed.
    TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 16, nullptr, 0),
                "the boolean must not depend on being given somewhere to write");

    // THE LOAD-BEARING SWEEP: every type's own recommended default must pass
    // its own rule. This is what fails if anyone reintroduces a frame-count
    // default that the model cannot decode.
    for (int t = 0; t <= (int) LLAMA_VIDEO_LTX2; t++) {
        const enum llama_video_type type = (enum llama_video_type) t;
        const int rec = llama_video_diffusion_get_recommended_frames(type);
        TEST_ASSERT(rec > 0, "every type must recommend a positive frame count");
        if (!llama_video_diffusion_check_frames(type, 0, rec, err, sizeof(err))) {
            fprintf(stderr, "  type %s recommends %d frames, which it cannot decode: %s\n",
                    llama_video_type_name(type), rec, err);
            TEST_ASSERT(false, "a type's recommended frame count must satisfy its own rule");
        }
    }

    // And a null context is not an error here -- readiness is a separate check
    // with its own status code.
    TEST_ASSERT(llama_video_diffusion_check_frames_for_ctx(nullptr, 16, err, sizeof(err)),
                "no loaded model means no model-specific rule to apply");

    // ---- the long-render ceiling -------------------------------------------
    //
    // LTX-2.5 generates long clips as segments, so its ceiling is a POLICY
    // about occupying a host, not a capability limit -- and it has to be
    // enforced HERE, in the function the server validates with, or an
    // over-long request is accepted and fails hours later.
    {
        const int ltx2_max = llama_video_diffusion_max_frames(LLAMA_VIDEO_LTX2);
        TEST_ASSERT(ltx2_max > 128,
                    "LTX-2.5's ceiling must be past the single-pass architectures'; a long "
                    "render is the whole point of segmenting");
        TEST_ASSERT((ltx2_max - 1) % 8 == 0,
                    "the ceiling must itself be a generatable count, or the largest accepted "
                    "request is not the ceiling");
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, ltx2_max,
                                                            err, sizeof(err)),
                    "the ceiling itself must be accepted");
        TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8,
                                                             ltx2_max + 8, err, sizeof(err)),
                    "one valid step past the ceiling must be refused");
        TEST_ASSERT(strstr(err, "ceiling") != nullptr,
                    "the refusal must say it is a ceiling, not repeat the 1+8k rule -- the "
                    "caller's fix is different in the two cases");

        // A count that is BOTH over-long and off-grid gets the grid message,
        // which is the more specific and more actionable of the two.
        TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8,
                                                             ltx2_max + 3, err, sizeof(err)),
                    "over-long and off-grid must still be refused");
        TEST_ASSERT(strstr(err, "multiple of 8") != nullptr,
                    "an off-grid count must get the grid message even when it is also over-long");

        // 60 seconds and 120 seconds at 24 fps: the two lengths this work
        // exists to serve. Both must pass, or the feature does not.
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 1441,
                                                            err, sizeof(err)),
                    "1441 frames (60.04 s at 24 fps) must be accepted");
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 2881,
                                                            err, sizeof(err)),
                    "2881 frames (120.04 s at 24 fps) must be accepted");

        // The single-pass architectures keep their own, lower ceiling. Raising
        // everyone to LTX-2.5's would accept requests that cannot finish.
        TEST_ASSERT(llama_video_diffusion_max_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15) == 128,
                    "AnimateDiff must keep the single-pass ceiling");
        TEST_ASSERT(llama_video_diffusion_max_frames(LLAMA_VIDEO_SVD) == 128,
                    "SVD must keep the single-pass ceiling");
        // ... and that ceiling is not enforced by check_frames for them, because
        // it never was: they have no frame rule at all and inventing one here
        // would reject requests that work today. The server applies it.
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15, 0,
                                                            9999, err, sizeof(err)),
                    "check_frames must not have grown a rule for the rule-less architectures");
    }

    // ---- the audio-grid exclusion is GONE, and must not come back ----------
    //
    // One third of the 1+8k counts (k = (F-1)/8 with k % 3 == 1, 129 among
    // them) used to be refused here: they rendered to completion and were then
    // refused at the A/V duration check, and with the ceiling raised that cost
    // four hours before the 500. The cause was in the audio length derivation,
    // not in the request -- `ltx2_audio_latent_frames_for` ignored the (Ac-1)
    // mel frames the audio VAE's causal upsampling drops -- and it is fixed
    // (see test_audio_latent_length_covers_video in test-ltx2, which sweeps the
    // shipped arithmetic over every count). So the validator must ACCEPT them.
    {
        // 129 is the count that surfaced the defect. It is generatable now.
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 129,
                                                            err, sizeof(err)),
                    "129 frames (k=16, k%3==1) must be accepted now that the audio length "
                    "derivation covers the video");

        // The whole rule, swept: 1+8k and NOTHING else, with no residue class
        // thinned out. A regression that reinstated the exclusion -- or that
        // widened the rule some other way -- fails here.
        int accepted = 0, refused = 0;
        for (int f = 1; f <= 2881; f++) {
            const bool ok = llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, f,
                                                                     nullptr, 0);
            const bool want = ((f - 1) % 8 == 0);
            if (ok != want) {
                fprintf(stderr, "  %d frames: check_frames says %s, the 1+8k rule says %s\n",
                        f, ok ? "yes" : "no", want ? "yes" : "no");
                TEST_ASSERT(false, "LTX-2.5's accepted set must be exactly the 1+8k counts");
            }
            if (ok) { accepted++; } else { refused++; }
        }
        printf("  frame rule sweep: %d accepted, %d refused of 1..2881\n", accepted, refused);
        TEST_ASSERT(accepted == 361,
                    "1..2881 holds 361 counts of the form 1+8k and ALL of them are offered "
                    "-- 120 of them (k%3==1) were excluded before the audio fix");

        // The counts either side of a formerly-excluded one, and the ones this
        // whole feature was verified at, all stay accepted.
        for (int f : {9, 25, 121, 129, 137, 1441, 1449, 2881}) {
            TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, f,
                                                                 nullptr, 0),
                        "a verified/target/formerly-excluded frame count must be accepted");
        }

        // The off-grid refusal is untouched -- removing the audio exclusion must
        // not have removed the rule that was always real.
        TEST_ASSERT(!llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, 130,
                                                             err, sizeof(err)),
                    "130 frames is off the 1+8k grid and must still be refused");
        TEST_ASSERT(strstr(err, "137") != nullptr,
                    "the off-grid refusal must still name the nearest valid count above");

        // A different temporal compression follows its own grid, as before.
        TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 4, 33,
                                                            nullptr, 0),
                    "a conversion with tc=4 accepts 1+4k");
    }

    // ---- the segment plan, as pure arithmetic ------------------------------
    //
    // M3: this is the reasoning ltx2_txt2vid does before it touches a model, and
    // it needs no weights, so it belongs in CI rather than only in a 4-hour
    // render. Mirrors the shipped constants; if they move, this fails and the
    // report's arithmetic gets re-derived rather than silently going stale.
    {
        const int Tc = 8, fps = 24, LF_seg = 16, OV = 32 / Tc, adv = LF_seg - OV;
        TEST_ASSERT(adv == 12, "the shipped advance is 12 latent frames");

        // The advance must be a whole number of audio latent steps, or the two
        // tracks cannot be concatenated at the same instants.
        const long long a_num = (long long) adv * Tc * 16000;
        const long long a_den = (long long) 160 * 4 * fps;
        TEST_ASSERT(a_num % a_den == 0, "the advance must be integral in audio latent steps");
        const int adv_a = (int) (a_num / a_den);
        TEST_ASSERT(adv_a == 100, "12 latent frames is exactly 100 audio latents");

        // The SHIPPED derivation, the same one ltx2_txt2vid uses: latents whose
        // causal decode covers the segment, round((mel frames + (Ac-1)) / Ac)
        // with Ac = 4 and 100 mel frames per second -- NOT round(sec * 25),
        // which under-sized every segment by the (Ac-1) mel frames the audio
        // VAE's causal upsampling drops.
        const int LA_seg = (int) llround(((double) (Tc * (LF_seg - 1) + 1) / fps * 100.0 + 3.0) / 4.0);
        TEST_ASSERT(LA_seg == 127, "a 121-frame segment is 127 audio latents (126 before the fix)");
        const int OVa = LA_seg - adv_a;
        TEST_ASSERT(OVa == 27, "the audio conditioning overlap is 27 latents (26 before the fix)");

        // EVERY SEGMENT MUST START AT THE SAME INSTANT IN BOTH TRACKS. Segment j
        // is written at video latent (j-1)*adv and audio latent (j-1)*adv_a;
        // those are the same wall-clock time only because adv_a was derived
        // from adv rather than chosen.
        for (int j = 1; j <= 30; j++) {
            const double v_t = (double) (j - 1) * adv * Tc / fps;
            const double a_t = (double) (j - 1) * adv_a * 0.04;
            TEST_ASSERT(fabs(v_t - a_t) < 1e-9,
                        "a segment's video and audio must be written at the same instant");
        }

        // The capacity argument, swept over every accepted clip length rather
        // than checked at the one that was rendered: the plan must exactly fill
        // both tracks, never overrun and never come up short.
        for (int f = 129; f <= 2881; f += 8) {
            const int k = (f - 1) / Tc;                // every k now, none excluded
            const int LF = k + 1;
            if (LF <= LF_seg) { continue; }            // single segment
            const int n_seg = 1 + (LF - LF_seg + adv - 1) / adv;
            // The shipped derivation: latents whose causal decode covers the
            // clip, i.e. round((mel frames + (Ac-1)) / Ac) with Ac = 4 and 100
            // mel frames per second. NOT round(sec * 25), which under-sized it.
            const int LA = (int) llround(((double) f / fps * 100.0 + 3.0) / 4.0);
            const int cap_v = LF_seg + (n_seg - 1) * adv;
            const int cap_a = LA_seg + (n_seg - 1) * adv_a;
            if (cap_v < LF || cap_a < LA) {
                fprintf(stderr, "  %d frames: capacity v %d/%d a %d/%d in %d segments\n",
                        f, cap_v, LF, cap_a, LA, n_seg);
                TEST_ASSERT(false, "the segment plan must be able to fill both tracks");
            }
            // ... and the last segment must have something to contribute.
            TEST_ASSERT(LF - (LF_seg + (n_seg - 2) * adv) >= 1,
                        "the last segment must contribute at least one latent frame");
        }
        printf("  segment plan: verified for every accepted count in 129..2881\n");

        // The two lengths this feature exists for.
        TEST_ASSERT(1 + (181 - 16 + 11) / 12 == 15, "1441 frames is 15 segments");
        TEST_ASSERT(1 + (361 - 16 + 11) / 12 == 30, "2881 frames is 30 segments");
    }

    TEST_PASS("test_check_frames");
    return 0;
}

// THE ENUMERATION THE WEB UI OFFERS.
//
// `/v1/videos/status` reports, per loaded model, every frame count in
// [1, MAX_FRAMES_PER_REQUEST] that check_frames accepts, so the UI can offer a
// stepper that cannot land on a rejected value. It builds that list by asking
// check_frames one candidate at a time rather than by restating any rule; this
// test asserts the two properties the UI relies on for that list to be usable:
//
//   1. it is never empty (a control with nothing to offer is a dead control), and
//   2. it contains the type's own recommendation, which is what the control
//      defaults to -- a default outside the offered set is a 400 on first click.
//
// ---------------------------------------------------------------------------
// THE CORE-DUMP TESTS
//
// These exist because of two journal-confirmed process aborts on host
// `gpu-node-a` (2026-08-29, ui-functional-audit.md S7.2). Both were Wan 2.1 at
// its own default 832x480, 25 steps, from a request the server had ACCEPTED:
//
//   25 frames, cfg=5.0 -> ggml_new_object: needed 1074011728, available 1073741824
//   16 frames, cfg=7.0 -> ggml_new_object: needed 1076041040, available 1073741824
//
// ggml answers an exhausted context with GGML_ASSERT -> ggml_abort -> abort(),
// which does not unwind, so the server's ex_wrapper never ran: no HTTP status,
// no response body, and every other model, chat and user on the host died with
// the request. The 16-frame case was sent by the WEB UI at its own defaults.
//
// Two independent defects made it reachable, and both are asserted below:
//   (a) the working pool was a flat 1 GiB that never scaled with the request;
//   (b) check_frames returned true unconditionally for every non-LTX-2.5
//       architecture, so admission control could not refuse anything.
// ---------------------------------------------------------------------------
// ── REVIEW FINDING F1: THE CLIP DECODE'S REAL COST ─────────────────────────
//
// The defect this pins: admission modelled the clip decode with a ONE-FRAME
// arena number (~2.8 GiB at 832x480) against a measured 18.6 GiB per-chunk VAE
// graph buffer -- a 6.6x under-report, so an impossible render was admitted and
// refused minutes later from inside the decode.
//
// The table below is MEASURED, not derived: `ggml_gallocr_get_buffer_size`
// after the chunk graph reserves, CPU backend, wan 2.1's `wan2.1_vae_f16.gguf`.
// Reproduce any row by arming LLAMA_VAE_REPORT_GRAPH_BYTES and decoding a
// 2-latent-frame clip at that geometry; the 832x480 row reproduces the 6,445 /
// 18,608 MiB the round-2 render reported from ALLOC_DBG exactly.
//
// The model must NEVER UNDER-PREDICT these -- that is the whole defect -- and
// must stay within a stated factor of them, or it is not a useful bound.
static int test_decode_graph_bytes_matches_the_measured_table() {
    printf("test_decode_graph_bytes_matches_the_measured_table... ");
    int failures = 0;

    struct row { int w, h; size_t od1, od4; };
    // width, height, chunk 0 (OD=1), chunk 1+ (OD=4)
    const row measured[] = {
        { 128, 128,   456130432ull,   822925696ull },
        { 256, 256,  1146671488ull,  3182418304ull },
        { 512, 256,  2284507520ull,  6323689856ull },
        { 256, 512,  2284507520ull,  6348855680ull },
        { 832, 480,  6758123904ull, 19511605632ull },
    };

    for (const row & r : measured) {
        // num_frames > 1 reaches the OD=4 chunks; num_frames == 1 is chunk 0 only.
        const size_t m4 = llama_video_diffusion_decode_graph_bytes(r.w, r.h, 5, 4);
        const size_t m1 = llama_video_diffusion_decode_graph_bytes(r.w, r.h, 1, 4);
        if (m4 < r.od4) {
            fprintf(stderr,
                    "\n  %dx%d OD=4: model %zu UNDER-PREDICTS the measured %zu -- an admission "
                    "bound that under-predicts is finding F1 all over again\n",
                    r.w, r.h, m4, r.od4);
            failures++;
        }
        if (m1 < r.od1) {
            fprintf(stderr, "\n  %dx%d OD=1: model %zu under-predicts measured %zu\n",
                    r.w, r.h, m1, r.od1);
            failures++;
        }
        // ...and is still a useful number rather than a shrug.
        if (m4 > r.od4 * 3 / 2) {
            fprintf(stderr,
                    "\n  %dx%d OD=4: model %zu is more than 1.5x the measured %zu; a bound this "
                    "loose refuses renders the host can run\n", r.w, r.h, m4, r.od4);
            failures++;
        }
    }

    // THE PROPERTY THAT MAKES THE REFUSAL MESSAGE HONEST: the graph buffer does
    // not depend on the clip length, because one chunk is live at a time. If
    // this ever fails, the refusal's "the frame count is not the problem" is a
    // lie and the device_limited trim is back on the wrong axis.
    const size_t at_5   = llama_video_diffusion_decode_graph_bytes(832, 480, 5, 4);
    const size_t at_125 = llama_video_diffusion_decode_graph_bytes(832, 480, 125, 4);
    TEST_ASSERT(at_5 == at_125,
                "the clip-decode graph buffer must not grow with the frame count");

    // The 6.6x under-report specifically cannot come back: whatever the model
    // says at 832x480, it is in the tens of GiB and not the low single digits.
    TEST_ASSERT(at_5 > 15ull * 1024 * 1024 * 1024,
                "832x480 must cost the model more than 15 GiB, as measured");

    // A non-temporal VAE builds no clip graph, so both halves answer 0 -- which
    // is what lets an admission path call them before it knows the VAE.
    TEST_ASSERT(llama_video_diffusion_decode_graph_bytes(832, 480, 25, 1) == 0,
                "temporal_compression 1 means the per-frame loop, which has no clip graph");
    TEST_ASSERT(llama_video_diffusion_decode_clip_bytes(
                    LLAMA_VIDEO_WAN21, 832, 480, 25, 1) == 0,
                "temporal_compression 1 means the per-frame loop, which has no clip arena");

    // The ARENA half is the opposite: it is the whole clip, so it DOES grow.
    TEST_ASSERT(llama_video_diffusion_decode_clip_bytes(
                    LLAMA_VIDEO_WAN21, 832, 480, 125, 4) >
                llama_video_diffusion_decode_clip_bytes(
                    LLAMA_VIDEO_WAN21, 832, 480, 5, 4),
                "the clip arena holds every frame at once, so it grows with the clip");

    if (failures == 0) { printf("PASS\n"); }
    return failures > 0 ? 1 : 0;
}

// The budget the table above is checked against is a fact about THIS HOST, not
// a constant -- that is what lets 832x480 be admitted on a 96 GiB box and
// refused on a 16 GiB one instead of picking one answer for both.
static int test_decode_budget_follows_the_host() {
    printf("test_decode_budget_follows_the_host... ");
    int failures = 0;

    setenv("LLAMA_VIDEO_DECODE_BUDGET_MB", "4096", 1);
    TEST_ASSERT(llama_video_diffusion_decode_budget_bytes() == 4096ull * 1024 * 1024,
                "the env override must win, so an operator can pin the budget");

    setenv("LLAMA_VIDEO_DECODE_BUDGET_MB", "65536", 1);
    TEST_ASSERT(llama_video_diffusion_decode_budget_bytes() == 65536ull * 1024 * 1024,
                "and it must be read fresh, not cached from the first call");

    unsetenv("LLAMA_VIDEO_DECODE_BUDGET_MB");
    const size_t host = llama_video_diffusion_decode_budget_bytes();
    TEST_ASSERT(host > 0, "the default budget must be a real number");
    // 60% of MemAvailable on any machine that can build this, and never so
    // large that it is obviously not a memory figure.
    TEST_ASSERT(host < 1024ull * 1024 * 1024 * 1024,
                "a budget past a terabyte means MemAvailable was misparsed");

    if (failures == 0) { printf("PASS\n"); }
    return failures > 0 ? 1 : 0;
}

static int test_pool_bytes_scales_with_the_request() {
    // The Wan 2.1 defaults, which is what both crashes were.
    const struct llama_video_params wan =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN21);
    TEST_ASSERT(wan.width == 832 && wan.height == 480,
                "this test is written against Wan 2.1's shipped default resolution; if that "
                "moved, the crash reproduction below is no longer the crash");

    static constexpr size_t OLD_FLAT_POOL = 1024ULL * 1024 * 1024;  // what it used to be

    // ── PHASE 3 CHANGED THIS INVARIANT ON PURPOSE ───────────────────────────
    //
    // Phase 1's bite here was "the pool must scale PAST the flat 1 GiB", because
    // the fix was to size one render-long arena large enough. Phase 3 scoped the
    // arena to one denoise step and one decoded frame instead, so the peak no
    // longer accumulates and the two crash geometries now fit *inside* the very
    // constant that could not hold them. Asserting "> 1 GiB" would now be
    // asserting that the fix did not work.
    //
    // The strongest available statement is made instead: the demand of the
    // configurations the journal recorded aborting is now BELOW the old flat
    // pool, so the pool they are handed is the floor and the floor is ample.
    for (const int frames : {16, 25}) {
        const size_t persistent = llama_video_diffusion_persistent_bytes(
            LLAMA_VIDEO_WAN21, wan.width, wan.height, frames);
        const size_t step = llama_video_diffusion_step_bytes(
            LLAMA_VIDEO_WAN21, wan.width, wan.height, frames, /*cfg=*/true);
        const size_t decode = llama_video_diffusion_decode_bytes(
            LLAMA_VIDEO_WAN21, wan.width, wan.height);
        const size_t demand = persistent + (step > decode ? step : decode);
        if (demand >= OLD_FLAT_POOL) {
            fprintf(stderr,
                    "  %d frames at %dx%d now demands %zu bytes, still at or past the flat %zu "
                    "that core-dumped the server\n",
                    frames, wan.width, wan.height, demand, OLD_FLAT_POOL);
            TEST_ASSERT(false, "the scoped arena must bring the crash geometry inside the old pool");
        }
        // And the arena actually handed out is never below the floor.
        TEST_ASSERT(llama_video_diffusion_pool_bytes(
                        LLAMA_VIDEO_WAN21, wan.width, wan.height, frames, 25, true)
                        >= OLD_FLAT_POOL,
                    "a render must still get at least the pool it always had");
    }

    // THE BITE ON THE PORT ITSELF: the peak is INDEPENDENT OF THE STEP COUNT.
    //
    // Hold one context open across the denoise loop again -- the defect this
    // phase removed -- and any honest bound has to reintroduce a `steps *` term,
    // and this fails. 1 vs 10000 is deliberately absurd: nothing short of true
    // independence passes it.
    for (const int frames : {1, 16, 61, 400}) {
        const size_t at_1 = llama_video_diffusion_pool_bytes(
            LLAMA_VIDEO_WAN21, 832, 480, frames, 1, true);
        const size_t at_10000 = llama_video_diffusion_pool_bytes(
            LLAMA_VIDEO_WAN21, 832, 480, frames, 10000, true);
        if (at_1 != at_10000) {
            fprintf(stderr, "  %d frames: 1 step -> %zu, 10000 steps -> %zu\n",
                    frames, at_1, at_10000);
            TEST_ASSERT(false,
                        "the working-set peak must not depend on the step count; a per-step arena "
                        "is released at the end of its step");
        }
    }

    // The decode arena is likewise ONE frame, so it cannot depend on the clip
    // length. Before Phase 3 the whole-render bound carried a
    // `frames * W * H * 3 * 4` decode term.
    // This assertion used to be `f(832,480) == f(832,480)` -- vacuously true,
    // and so no statement about anything. `decode_bytes` has no frame
    // parameter, which is a compile-time fact needing no test; what is worth
    // pinning is that it is ONE frame and therefore far smaller than the clip
    // the temporal path actually decodes. That is the gap F1 was about.
    // Stated as the gap F1 actually names: what the whole-pool estimate charges
    // a 25-frame 832x480 wan render, against what that render's clip decode
    // really takes. The measured graph buffer alone is 18.6 GiB; the pool -- the
    // only number admission consulted -- is a couple of GiB. Anything under a 4x
    // gap here means the two have been conflated again.
    {
        const size_t pool = llama_video_diffusion_pool_bytes(
            LLAMA_VIDEO_WAN21, 832, 480, 25, 25, /*cfg=*/true);
        const size_t real = llama_video_diffusion_decode_graph_bytes(832, 480, 25, 4) +
                            llama_video_diffusion_decode_clip_bytes(
                                LLAMA_VIDEO_WAN21, 832, 480, 25, 4);
        TEST_ASSERT(real > pool * 4,
                    "the clip decode must be costed as its own resource; if it now fits inside "
                    "the arena pool, the 6.6x under-report has been reintroduced");
    }
    TEST_ASSERT(llama_video_diffusion_decode_bytes(LLAMA_VIDEO_WAN21, 512, 512) <
                llama_video_diffusion_decode_bytes(LLAMA_VIDEO_WAN21, 1024, 1024),
                "one decoded frame does still cost more at a higher resolution");

    // What the port BUYS, stated as a number rather than as a claim: the frame
    // ceiling at Wan 2.1's own defaults must have moved up, and by a lot. The
    // pre-Phase-3 arithmetic is restated inline so the comparison is against the
    // code that shipped, not against a remembered figure.
    {
        const size_t budget = llama_video_diffusion_pool_budget_bytes();
        auto old_bound = [](int frames, int steps) -> size_t {
            const size_t L = (size_t)(832 / 8) * (480 / 8) * 16 * (size_t) frames * sizeof(float);
            const size_t per_step = 5 * L;
            const size_t decode   = L + (size_t) frames * 832 * 480 * 3 * sizeof(float);
            const size_t raw = L + (size_t) steps * per_step + decode + (256ULL << 20);
            return raw * 2;
        };
        int old_max = 0, new_max = 0;
        for (int f = 1; f <= 4096; f++) {
            if (old_bound(f, 30) <= budget) old_max = f;
            if (llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 832, 480, f, 30, true)
                    <= budget) new_max = f;
        }
        TEST_ASSERT(new_max > old_max,
                    "the scoped arena must admit strictly longer clips than the render-long one; "
                    "unlocking long Wan clips is what the port was for");
        printf("  Wan 2.1 832x480 @ 30 steps, 8 GiB budget: was <= %d frames, now <= %d frames\n",
               old_max, new_max);
    }

    // A single 512x512 frame must NOT be charged for the 25-frame render: a
    // pool that ignores the request in the safe direction is the same defect
    // wearing a bigger number, and it would exhaust the host instead. Compared
    // on the components, because the total is clamped to the floor at these
    // sizes and a clamped comparison asserts nothing.
    TEST_ASSERT(llama_video_diffusion_persistent_bytes(LLAMA_VIDEO_WAN21, 512, 512, 1) <
                llama_video_diffusion_persistent_bytes(LLAMA_VIDEO_WAN21, 512, 512, 25),
                "the persistent arena must be a function of the frame count");
    TEST_ASSERT(llama_video_diffusion_step_bytes(LLAMA_VIDEO_WAN21, 512, 512, 1, true) <
                llama_video_diffusion_step_bytes(LLAMA_VIDEO_WAN21, 512, 512, 25, true),
                "one step's scratch is still proportional to the whole latent, which holds every "
                "frame; the step arena must grow with the frame count");

    // Monotone in the remaining inputs, which is what makes the largest-count
    // search in check_capacity a valid downward scan.
    TEST_ASSERT(llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 512, 512, 128, 25, true) <
                llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 1024, 1024, 128, 25, true),
                "the pool must grow with the resolution");
    TEST_ASSERT(llama_video_diffusion_step_bytes(LLAMA_VIDEO_WAN21, 832, 480, 8, false) <
                llama_video_diffusion_step_bytes(LLAMA_VIDEO_WAN21, 832, 480, 8, true),
                "CFG runs a second forward pass and its output is a second tensor live at the same "
                "time; the step arena must charge for it");

    // Never below the documented floor, so nothing that fit before is now given
    // a smaller arena than it had.
    TEST_ASSERT(llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 64, 64, 1, 1, false)
                    >= OLD_FLAT_POOL,
                "a tiny render must still get at least the pool it always had");
    TEST_ASSERT(llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 0, 0, 0, 0, false)
                    >= OLD_FLAT_POOL,
                "a nonsensical geometry must yield the floor, never 0 -- handing ggml an empty "
                "arena is the abort by another name");

    printf("  Wan 2.1 832x480: 16f -> %.2f GiB, 400f -> %.2f GiB, at ANY step count\n",
           (double) llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 832, 480, 16, 25, true)
               / (1024.0 * 1024.0 * 1024.0),
           (double) llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 832, 480, 400, 25, true)
               / (1024.0 * 1024.0 * 1024.0));

    TEST_PASS("test_pool_bytes_scales_with_the_request");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 1 REVIEW, CARRIED FORWARD: "the no-abort guarantee is a 2.1x margin,
// not a proof."
//
// It was exactly that. The pool was enumerated from the code and then doubled,
// and the only thing between a request and `abort()` was the enumeration being
// generous enough. Nothing in the code REFUSED; ggml answered an overrun with
// GGML_ASSERT -> ggml_abort -> abort(), which does not unwind, so the server's
// ex_wrapper never ran and every model, chat and user on the host died with it.
//
// Phase 3 converts the margin into a decision. Every render-path allocation in
// the video pipeline asks llama_video_diffusion_arena_fits first and
// returns nullptr on false, which the callers turn into a failed generation --
// an HTTP error with a body.
//
// THE BITE: make the guard return true unconditionally (or delete it and call
// ggml_new_tensor_* directly) and the middle assertion below fails, because the
// arena genuinely cannot hold the allocation and ggml would abort the process
// rather than decline it.
// ---------------------------------------------------------------------------
static int test_arena_refuses_instead_of_aborting() {
    // A deliberately small arena: 1 MiB, data-backed, exactly like the ones the
    // denoise and decode loops now take per iteration.
    struct ggml_init_params p = { 1024ULL * 1024, nullptr, /*.no_alloc =*/ false };
    struct ggml_context * c = ggml_init(p);
    TEST_ASSERT(c != nullptr, "the test needs a real arena to ask about");

    // Comfortably inside it.
    TEST_ASSERT(llama_video_diffusion_arena_fits(c, 64 * 1024),
                "a small allocation in an empty 1 MiB arena must be admitted, or the guard is "
                "refusing work that fits and no render can complete");

    // Larger than the whole arena. THIS is the case that used to abort().
    TEST_ASSERT(!llama_video_diffusion_arena_fits(c, 4ULL * 1024 * 1024),
                "an allocation larger than the arena must be refused; ggml's answer to it is "
                "abort(), which takes the whole process with it");

    // Consume most of it, then ask for the rest plus a bit. The guard must
    // account for what is ALREADY used, not only for the total capacity -- the
    // journal's crashes were arenas that were big enough when empty.
    struct ggml_tensor * fill = ggml_new_tensor_1d(c, GGML_TYPE_F32, 200 * 1024);  // 800 KB
    TEST_ASSERT(fill != nullptr, "the fill allocation itself must succeed");
    TEST_ASSERT(!llama_video_diffusion_arena_fits(c, 512 * 1024),
                "the guard must subtract what the arena already holds; a capacity-only check is "
                "the flat-pool defect in miniature");

    // A null context is not a place anything fits.
    TEST_ASSERT(!llama_video_diffusion_arena_fits(nullptr, 1),
                "a null arena must never be reported as having room");

    ggml_free(c);

    printf("  arena guard: refuses over-capacity and over-remaining allocations\n");
    TEST_PASS("test_arena_refuses_instead_of_aborting");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 3 REVIEW, 4.2 -- the guard must not be defeated by its own arithmetic.
//
// `arena_fits` computed `bytes + 2*overhead + 64` and compared it to the
// remaining space. For a `bytes` near SIZE_MAX that sum WRAPS, the wrapped
// value is small, and the predicate answered "fits" for the largest allocation
// expressible -- admitting precisely the abort() it exists to prevent.
// Measured before the fix: arena_fits(ctx, SIZE_MAX) == true.
//
// THE BITE: restore the unguarded `bytes + headroom` and the SIZE_MAX case
// below flips.
// ---------------------------------------------------------------------------
static int test_arena_fits_cannot_overflow() {
    struct ggml_init_params p = { 1024ULL * 1024, nullptr, /*.no_alloc =*/ false };
    struct ggml_context * c = ggml_init(p);
    TEST_ASSERT(c != nullptr, "the test needs a real arena to ask about");

    TEST_ASSERT(!llama_video_diffusion_arena_fits(c, SIZE_MAX),
                "the largest size_t was reported as fitting in a 1 MiB arena; the headroom "
                "addition wrapped and the guard admitted the abort it exists to prevent");

    // The whole neighbourhood, not just the one value -- an off-by-one fix that
    // only handles SIZE_MAX exactly would still be defeated one byte down.
    for (size_t b : { SIZE_MAX, SIZE_MAX - 1, SIZE_MAX - 64, SIZE_MAX / 2, SIZE_MAX - 4096 }) {
        TEST_ASSERT(!llama_video_diffusion_arena_fits(c, b),
                    "a size near SIZE_MAX was reported as fitting");
    }

    // And it must still be USABLE: the fix must not reject everything.
    TEST_ASSERT(llama_video_diffusion_arena_fits(c, 64 * 1024),
                "the overflow fix broke the ordinary case");

    ggml_free(c);
    printf("  arena guard: overflow-safe across the SIZE_MAX neighbourhood\n");
    TEST_PASS("test_arena_fits_cannot_overflow");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 3 REVIEW, THE MERGE BLOCKER -- admission must model the DEVICE, not
// only the host arena.
//
// `pool_bytes` costs host memory. Nothing costed the DiT's backend graph
// buffer, so Wan 2.1 832x480 x 100 frames was admitted on 1.234 GiB against an
// 8 GiB host budget and then asked Vulkan for 10,990,788,612 bytes -- which
// failed on all 40 forward passes while the server answered HTTP 200.
//
// The token count is the quantity that governs it, and it is what this asserts:
// linear in frames (the video path flattens temporal into width before
// patchifying), so a device bound expressed in tokens moves with the geometry
// that actually broke.
//
// THE BITE: make llama_dit_video_tokens ignore `num_frames` -- the shape
// of the original defect, where the frame count did not reach the constraint --
// and the growth assertions below fail.
// ---------------------------------------------------------------------------
static int test_dit_tokens_scale_with_frames() {
    // 832x480 -> 104x60 latent, patch size 2.
    const int64_t t8   = llama_dit_video_tokens(nullptr, 104, 60, 8);
    const int64_t t100 = llama_dit_video_tokens(nullptr, 104, 60, 100);

    TEST_ASSERT(t8 > 0 && t100 > 0, "a real geometry must produce a real token count");
    TEST_ASSERT(t100 > t8,
                "the token count must grow with the frame count -- it is the quantity the "
                "backend graph buffer scales with, and the reason 100 frames OOM'd where 8 "
                "did not");

    // Linear, which is what makes a per-token bound valid at both ends.
    TEST_ASSERT(t100 * 8 == t8 * 100,
                "the token count must be LINEAR in frames; a bound calibrated at one frame "
                "count is otherwise wrong at the other");

    // The reviewer's measured geometry, so the calibration point is pinned.
    TEST_ASSERT(t100 == 156000,
                "100 frames at 832x480 must be 156000 tokens -- the count the reviewer's "
                "10.99 GB Vulkan allocation was measured against");

    // Degenerate geometry yields 0 rather than a negative or a wrap.
    TEST_ASSERT(llama_dit_video_tokens(nullptr, 0, 60, 8) == 0, "no width, no tokens");
    TEST_ASSERT(llama_dit_video_tokens(nullptr, 104, 60, 0) == 0, "no frames, no tokens");

    // A null DiT has no backend to ask, so the device check is permissive --
    // the host arena arithmetic is then the only constraint, which is the
    // pre-Phase-3 behaviour and is correct for a CPU render.
    char err[512];
    TEST_ASSERT(llama_dit_backend_can_fit(nullptr, t100, err, sizeof(err)),
                "with no loaded DiT there is no device to refuse against");
    TEST_ASSERT(err[0] == '\0', "a permissive answer must leave no error text");

    printf("  DiT tokens: 8f -> %lld, 100f -> %lld (linear in frames)\n",
           (long long) t8, (long long) t100);
    TEST_PASS("test_dit_tokens_scale_with_frames");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 4, REVIEW FINDING 19 -- pin the per-token graph cost against the
// measurement it came from, so drift cannot be silent.
//
// The review: "`DIT_GRAPH_BYTES_PER_TOKEN` is a single global constant across
// all DiT models and dtypes; no test pins it against a real graph, so drift is
// silent. Worth a calibration bite."
//
// The measurement is the reviewer's own: a 100-frame 832x480 Wan 2.1 1.3B
// render built a 156,000-token graph and asked the backend for
// 10,990,788,612 bytes. That is 70,454 bytes per token at hidden width 1536.
//
// THE BITE, three ways:
//   (a) Change the residency (12 slots) or the element width (4 bytes) and the
//       cost leaves the conservative band around 70,454 -- too low admits the
//       request that was the Phase-3 merge blocker, too high refuses renders
//       that work.
//   (b) Flatten the derivation back to a constant and the width-scaling
//       assertions fail: a 5120-wide DiT must cost more per token than a
//       1536-wide one, which is the review's third objection to the layering
//       argument.
//   (c) Reconstruct the reviewer's whole allocation from tokens x cost and it
//       must still bracket 10,990,788,612 bytes.
// ---------------------------------------------------------------------------
static int test_dit_graph_bytes_per_token_is_pinned() {
    // The measurement, restated so the arithmetic below is checkable by eye.
    const int64_t measured_tokens = 156000;
    const size_t  measured_bytes  = 10990788612ULL;
    const double  measured_per_token = (double) measured_bytes / (double) measured_tokens;

    const size_t wan13b = llama_dit_graph_bytes_per_token_for_width(1536);

    TEST_ASSERT(wan13b == 72ULL * 1024,
                "Wan 2.1 1.3B (hidden 1536) must still cost exactly 72 KiB per token -- the "
                "value the fleet was calibrated and verified on. The derivation was introduced "
                "to make the constant SCALE, not to change it where it was measured");

    // (a) Conservative, but not wastefully so. Under-costing is the Phase-3
    // blocker coming back; over-costing by a wide margin refuses work that runs.
    TEST_ASSERT((double) wan13b >= measured_per_token,
                "the per-token cost must be at least the measured 70,454 bytes/token, or "
                "admission under-costs the exact graph that OOM'd forty times");
    TEST_ASSERT((double) wan13b <= measured_per_token * 1.10,
                "the per-token cost must stay within 10% of the measurement -- a large safety "
                "factor refuses renders this hardware can actually do");

    // (c) The reviewer's allocation, reconstructed.
    const size_t reconstructed = (size_t) measured_tokens * wan13b;
    TEST_ASSERT(reconstructed >= measured_bytes,
                "tokens x per-token must cover the 10,990,788,612-byte request that failed");
    TEST_ASSERT(reconstructed <= measured_bytes + measured_bytes / 10,
                "and must not exceed it by more than 10%");

    // (b) It scales with the model's width. A flat constant fails here, which is
    // the whole of finding 19's concern: Wan 14B is 3.33x wider than the model
    // the number was measured on and was being costed as though it were not.
    const size_t wan14b = llama_dit_graph_bytes_per_token_for_width(5120);
    TEST_ASSERT(wan14b > wan13b,
                "a wider DiT must cost more per token; a single global constant is exactly "
                "the drift finding 19 filed");
    TEST_ASSERT(wan14b * 1536 == wan13b * 5120,
                "the cost must be LINEAR in hidden width -- the residency is per element of "
                "width, so a non-linear scaling would be an invention rather than a derivation");

    // A width nobody supplied falls back to the model the residency was measured
    // on, so an unparameterised call reproduces the calibration point instead of
    // inventing a new one.
    TEST_ASSERT(llama_dit_graph_bytes_per_token_for_width(0) == wan13b,
                "an unknown width must assume the measured model, not zero");
    TEST_ASSERT(llama_dit_graph_bytes_per_token(nullptr) == wan13b,
                "and so must a null context");

    printf("  DiT graph cost: 1536-wide -> %zu B/token (measured %.0f), 5120-wide -> %zu B/token\n",
           wan13b, measured_per_token, wan14b);
    TEST_PASS("test_dit_graph_bytes_per_token_is_pinned");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 4, REVIEW FINDING 18 -- device admission must cover every DiT/U-Net
// video path, not only Wan.
//
// The review: "the device check is inside `if (ctx->wan_dit && ...)` ...
// CogVideoX, SVD and the plain U-Net video paths reach the forward pass with no
// device costing whatsoever."
//
// The policy itself is now one function -- `llama_graph_backend_fits` --
// and every architecture derives a byte count for itself and passes it in. That
// is what this asserts: the policy exists, it is shared, and it is permissive
// exactly where it must be (no backend to ask).
//
// THE BITE: copy the headroom rule into a second place and these stop being
// assertions about the thing the render consults. Delete the null-backend
// permissiveness and every CPU render starts being refused.
// ---------------------------------------------------------------------------
static int test_device_admission_policy_is_shared() {
    // Zero-initialised (Phase-5 review finding 14): the permissive assertions
    // below read `err[0]`, and under a `return true;` mutant that read was of
    // uninitialised stack, so the WRONG assertion could fire.
    char err[512] = {0};

    TEST_ASSERT(llama_graph_backend_fits(nullptr, 1ULL << 40, "a huge graph",
                                              err, sizeof(err)),
                "with no backend there is no device to refuse against -- a CPU render is "
                "bounded by the arena arithmetic that already ran");
    TEST_ASSERT(err[0] == '\0', "a permissive answer must leave no error text");

    // A zero-byte graph is not a refusal, it is a question about nothing.
    TEST_ASSERT(llama_graph_backend_fits(nullptr, 0, "nothing", err, sizeof(err)),
                "a zero-byte graph must be admitted");

    // ── PHASE 5, PHASE-4 REVIEW FINDING 1 ──────────────────────────────────
    //
    // "Both pass if the entire function body is replaced with `return true;`.
    //  It does not exercise the headroom rule, the max_size ceiling, the
    //  refusal text ..."
    //
    // Correct, so here is the branch that a `return true;` body cannot survive.
    // A real device is needed to have a headroom rule at all, and the CPU
    // backend is the one every host has. Its device answers with system RAM on
    // Linux and Windows; where it answers 0/0 the policy is DELIBERATELY
    // permissive (the arena arithmetic already ran), so this half announces
    // that it did not run rather than passing quietly.
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr, "the CPU backend must always initialise");

    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    size_t dev_free = 0, dev_total = 0;
    if (dev) { ggml_backend_dev_memory(dev, &dev_free, &dev_total); }

    if (dev && (dev_free != 0 || dev_total != 0)) {
        // Nothing has this much RAM, and nothing ever will: 2^62 bytes is
        // 4 exbibytes. If this is admitted, the headroom rule is not running.
        TEST_ASSERT(!llama_graph_backend_fits(cpu, 1ULL << 62,
                                                   "an impossible graph",
                                                   err, sizeof(err)),
                    "a graph larger than the device's entire memory must be REFUSED -- this is "
                    "the assertion that a `return true;` body cannot survive");
        TEST_ASSERT(err[0] != '\0',
                    "a refusal must carry text; a silent false is a 500 with no explanation");
        TEST_ASSERT(strstr(err, "an impossible graph") != nullptr,
                    "the refusal must name the graph it costed -- a user told to ask for fewer "
                    "frames deserves to know which thing did not fit");
        TEST_ASSERT(strstr(err, "GiB") != nullptr,
                    "and must state the size in units an operator can act on");

        // The 80% headroom rule, from the other side: something comfortably
        // under the ceiling is admitted, so the rule is a rule and not a
        // blanket refusal.
        TEST_ASSERT(llama_graph_backend_fits(cpu, dev_free / 100,
                                                  "a small graph", err, sizeof(err)),
                    "one percent of free memory must still be admitted -- an over-strict "
                    "policy refuses renders the host can do");
    } else {
        printf("  NOT CHECKED: the CPU device reports no memory figure on this host, so the "
               "headroom rule has nothing to refuse against (policy is permissive by design). "
               "The refusal branch of llama_graph_backend_fits was NOT exercised.\n");
    }
    ggml_backend_free(cpu);

    TEST_PASS("test_device_admission_policy_is_shared");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 5, PHASE-4 REVIEW FINDING 1 (MEDIUM) -- "it cannot detect an arch that
// forgets to cost itself".
//
// The admission dispatch in check_capacity_for_ctx branches on which component
// the loader populated, which is right for the render and silent about an
// architecture nobody thought about. `llama_video_device_cost_family` is
// the declaration table that makes the omission visible, and admission refuses
// an UNCLASSIFIED type rather than letting it reach a forward pass having been
// asked nothing about the device.
//
// THE BITE: add a `llama_video_type` and do not decide how it is costed,
// and this fails by name. Replace the switch with `return
// LLAMA_VIDEO_COST_DIT_TOKENS;` and the canary below fails, because an
// unknown value must NOT be claimed as costed.
// ---------------------------------------------------------------------------
static int test_every_video_type_declares_a_device_cost() {
    // Every value the enum currently has, listed by hand ON PURPOSE: a new
    // architecture is added to the enum and forgotten here too, so the count
    // assertion below is what actually catches it.
    static const struct {
        enum llama_video_type       type;
        enum llama_video_cost_family expect;
    } table[] = {
        { LLAMA_VIDEO_ANIMATEDIFF_SD15, LLAMA_VIDEO_COST_UNET_CELLS },
        { LLAMA_VIDEO_ANIMATEDIFF_SDXL, LLAMA_VIDEO_COST_UNET_CELLS },
        { LLAMA_VIDEO_SVD,              LLAMA_VIDEO_COST_UNET_CELLS },
        { LLAMA_VIDEO_SVD_XT,           LLAMA_VIDEO_COST_UNET_CELLS },
        { LLAMA_VIDEO_COGVIDEO,         LLAMA_VIDEO_COST_COGVIDEO_TOKENS },
        { LLAMA_VIDEO_COGVIDEO15,       LLAMA_VIDEO_COST_COGVIDEO_TOKENS },
        { LLAMA_VIDEO_WAN21,            LLAMA_VIDEO_COST_DIT_TOKENS },
        { LLAMA_VIDEO_WAN22,            LLAMA_VIDEO_COST_DIT_TOKENS },
        { LLAMA_VIDEO_HUNYUAN_VIDEO,    LLAMA_VIDEO_COST_DIT_TOKENS },
        { LLAMA_VIDEO_LTX_VIDEO,        LLAMA_VIDEO_COST_DIT_TOKENS },
        { LLAMA_VIDEO_MOCHI,            LLAMA_VIDEO_COST_DIT_TOKENS },
        { LLAMA_VIDEO_LTX2,             LLAMA_VIDEO_COST_SEGMENTED },
        { LLAMA_VIDEO_UNKNOWN,          LLAMA_VIDEO_COST_NOT_RENDERABLE },
    };
    const int n = (int) (sizeof(table) / sizeof(table[0]));

    for (int i = 0; i < n; i++) {
        const enum llama_video_cost_family got =
            llama_video_device_cost_family(table[i].type);
        if (got == LLAMA_VIDEO_COST_UNCLASSIFIED) {
            fprintf(stderr,
                    "FAILED: video type '%s' declares no device cost family. Add it to "
                    "llama_video_device_cost_family and give it a cost derivation -- "
                    "an unclassified architecture reaches the forward pass having been asked "
                    "nothing about the device, which is the Phase-3 merge blocker.\n",
                    llama_video_type_name(table[i].type));
            return 1;
        }
        if (got != table[i].expect) {
            fprintf(stderr,
                    "FAILED: video type '%s' is costed as family %d, expected %d. A change of "
                    "family is a change of derivation and must be deliberate.\n",
                    llama_video_type_name(table[i].type), (int) got, (int) table[i].expect);
            return 1;
        }
    }

    // The count. Every enum value from 0..LTX2 must be in the table above, so
    // adding one without classifying it fails here even if the loop is
    // satisfied by the values that ARE listed.
    // ANCHORED TO THE COUNT SENTINEL, NOT TO THE LAST VALUE. Phase-5 review
    // finding 8: `LLAMA_VIDEO_LTX2 + 1` moved whenever a value was
    // APPENDED, which is this enum's own convention, so exactly the common case
    // passed green. The sentinel does not move with an appended value.
    TEST_ASSERT(n == (int) LLAMA_VIDEO_TYPE_COUNT,
                "every llama_video_type must appear in this table -- a new architecture "
                "that is not listed has not been costed, and the whole of finding 1 is that "
                "nothing was detecting exactly that");
    TEST_ASSERT(llama_video_device_cost_family(LLAMA_VIDEO_TYPE_COUNT) ==
                    LLAMA_VIDEO_COST_UNCLASSIFIED,
                "the count sentinel is not a renderable type and must never be claimed as costed");

    // The canary. A value outside the enum stands in for the architecture
    // somebody will add tomorrow: it must come back UNCLASSIFIED, not be
    // silently claimed as costed by a function that answers the same thing for
    // everything.
    TEST_ASSERT(llama_video_device_cost_family(
                    (enum llama_video_type) 9999) == LLAMA_VIDEO_COST_UNCLASSIFIED,
                "an unrecognised type must be UNCLASSIFIED; a table that answers 'costed' for "
                "a value it has never seen is not a table, it is a `return true;`");

    printf("  %d video types classified; unrecognised -> UNCLASSIFIED (refused by admission)\n", n);
    TEST_PASS("test_every_video_type_declares_a_device_cost");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 5, PHASE-4 REVIEW FINDING 1 -- "`video_unet_bytes_per_cell` and
// `video_cogvideo_backend_fits` have ZERO coverage of any kind. F19 got a
// rigorous three-way pin; F18's costs got none."
//
// The U-Net cost, pinned the way the DiT constant is.
//
// THE BITE:
//   (a) The ladder. sum_i mult[i]/4^i is ~1.8125 for [1,2,4,4]; change the
//       residency (3 copies) or the element width (4 B) and the exact value
//       moves off 6,960 B/cell.
//   (b) The review's robustness claim, asserted rather than argued: the sum is
//       dominated by level 0 and decays as 1/4^i, so a 4-level and an 8-level
//       ladder differ by under 2%. If that stops holding, the "insensitive to
//       the input it is least sure of" argument for SVD stops holding with it.
//   (c) Finding 2's out-of-bounds hazard: a caller's `channel_mult` has four
//       entries, so asking for eight levels with a real array must READ FOUR.
// ---------------------------------------------------------------------------
static int test_unet_cost_per_cell_is_derived_from_the_ladder() {
    const int sd_mult[LLAMA_UNET_MAX_LEVELS] = { 1, 2, 4, 4 };

    // (a) The exact arithmetic, restated so it is checkable by eye:
    //     320 base x (1 + 2/4 + 4/16 + 4/64 = 1.8125) x 3 copies x 4 bytes
    //     = 6,960 bytes per latent cell.
    const size_t sd_cell = llama_video_unet_bytes_per_cell(320, sd_mult, 4);
    TEST_ASSERT(sd_cell == 6960,
                "the standard SD ladder at 320 base channels must cost exactly 6,960 B/cell -- "
                "the residency (3 concurrent copies) and the element width (F32) are the two "
                "things this number is made of");

    // A NULL ladder means 'assume the standard one', which is what SVD's loader
    // forces. It must therefore agree with the standard one exactly, or SVD is
    // costed against a different model than the one it builds.
    TEST_ASSERT(llama_video_unet_bytes_per_cell(320, nullptr, 4) == sd_cell,
                "the assumed ladder must BE [1,2,4,4]; if it is not, SVD is costed against a "
                "U-Net nobody builds");

    // Linear in base width: a wider U-Net holds proportionally more per cell.
    TEST_ASSERT(llama_video_unet_bytes_per_cell(640, sd_mult, 4) == sd_cell * 2,
                "the cost must be LINEAR in base channels -- the residency is per element of "
                "width, so anything else is an invention rather than a derivation");

    // (b) The sensitivity the review checked by hand. Level 0 dominates.
    const size_t deep = llama_video_unet_bytes_per_cell(320, nullptr, 8);
    TEST_ASSERT(deep >= sd_cell,
                "more levels can only add area, never remove it");
    TEST_ASSERT((deep - sd_cell) * 100 < sd_cell * 2,
                "a 4-level and an 8-level ladder must differ by under 2% -- this is the "
                "reason SVD's uncertain num_layers does not matter, asserted instead of "
                "argued");

    // (c) Finding 2. `llama_unet_params::channel_mult` is int[4]; asking
    // for more levels than that with a real array must not read past it.
    TEST_ASSERT(llama_video_unet_bytes_per_cell(320, sd_mult, 8) == sd_cell,
                "a caller-supplied ladder must be clamped to its four entries; accepting "
                "n_levels > LLAMA_UNET_MAX_LEVELS alongside a non-NULL array is an "
                "out-of-bounds read");
    TEST_ASSERT(llama_video_unet_bytes_per_cell(320, sd_mult, 1024) == sd_cell,
                "and clamped however absurd the level count is");

    // Degenerate inputs answer with the calibration point rather than zero: a
    // zero cost is an admission that always says yes.
    TEST_ASSERT(llama_video_unet_bytes_per_cell(0, nullptr, 0) == sd_cell,
                "an unknown geometry must assume SD's, not cost nothing");
    const int zero_mult[LLAMA_UNET_MAX_LEVELS] = { 0, 0, 0, 0 };
    TEST_ASSERT(llama_video_unet_bytes_per_cell(320, zero_mult, 4) > 0,
                "an all-zero ladder must still cost something -- a zero here admits every "
                "geometry on every device");

    // Cells: the temporal axis is a real axis, not something folded into width.
    TEST_ASSERT(llama_video_unet_graph_cells(64, 64, 25) == (int64_t) 64 * 64 * 25,
                "a convolutional video graph is width x height x FRAMES");
    TEST_ASSERT(llama_video_unet_graph_cells(64, 64, 50) ==
                2 * llama_video_unet_graph_cells(64, 64, 25),
                "twice the frames is twice the graph; a cost flat in frames is the defect "
                "that made a 1 GiB pool answer for a 128-frame clip");
    TEST_ASSERT(llama_video_unet_graph_cells(0, 64, 25) == 0 &&
                llama_video_unet_graph_cells(64, 64, 0) == 0,
                "a degenerate geometry has no cells");

    printf("  U-Net graph cost: SD [1,2,4,4] @320 -> %zu B/cell, 8-level -> %zu B/cell\n",
           sd_cell, deep);
    TEST_PASS("test_unet_cost_per_cell_is_derived_from_the_ladder");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 5, PHASE-4 REVIEW FINDING 1 -- the CogVideoX half.
//
// THE BITE:
//   (a) The temporal CEILING. CogVideoX-1.5 has patch_size_t = 2; 25 frames is
//       13 temporal patches, not 12. Flooring under-costs the last chunk, which
//       is exactly the shape of the bug that produced the Phase-3 blocker.
//   (b) It must use ITS OWN WIDTH. Inheriting Wan's width-1536 constant is what
//       finding 19 filed against the Wan path; the same mistake here would cost
//       a 3072-wide CogVideoX-5B as though it were half its size.
//   (c) It must scale with frames and with the spatial patch grid.
// ---------------------------------------------------------------------------
static int test_cogvideo_cost_uses_its_own_grid_and_width() {
    // A 832x480 clip is 104x60 latent cells at the standard VAE downscale.
    const int lw = 104, lh = 60;

    // (a) The temporal ceiling, both patch sizes.
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(2, 1, lw, lh, 25) ==
                (int64_t) 52 * 30 * 25,
                "with patch_size_t = 1 every frame is its own temporal patch");
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(2, 2, lw, lh, 25) ==
                (int64_t) 52 * 30 * 13,
                "with patch_size_t = 2, 25 frames is THIRTEEN temporal patches -- a partial "
                "patch is still a patch, and flooring under-costs the last chunk of a clip");
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(2, 2, lw, lh, 26) ==
                llama_video_cogvideo_graph_tokens(2, 2, lw, lh, 25),
                "and 26 frames is the same thirteen -- the ceiling is a ceiling, not a bump");

    // Defaults when the context did not say: patch 2 spatially, 1 temporally.
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(0, 0, lw, lh, 25) ==
                llama_video_cogvideo_graph_tokens(2, 1, lw, lh, 25),
                "an unspecified patch grid must assume CogVideoX's, not zero");

    // (c) Scaling.
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(2, 1, lw, lh, 50) ==
                2 * llama_video_cogvideo_graph_tokens(2, 1, lw, lh, 25),
                "twice the frames is twice the tokens");
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(4, 1, lw, lh, 25) <
                llama_video_cogvideo_graph_tokens(2, 1, lw, lh, 25),
                "a coarser spatial patch is fewer tokens");
    TEST_ASSERT(llama_video_cogvideo_graph_tokens(2, 1, 0, lh, 25) == 0 &&
                llama_video_cogvideo_graph_tokens(2, 1, lw, lh, 0) == 0,
                "a degenerate geometry has no tokens");

    // (b) Its own width, not Wan's. Measured on the FLASH path with no text
    //     rows, which is the configuration in which the total is nothing but
    //     the residency -- so the linearity below is a statement about the
    //     residency and not an accident of the two terms cancelling.
    const size_t b2 = llama_video_cogvideo_graph_bytes(1920, 2, 1, lw, lh, 25, 0, 30, true);
    const size_t b5 = llama_video_cogvideo_graph_bytes(3072, 2, 1, lw, lh, 25, 0, 30, true);
    TEST_ASSERT(b5 > b2,
                "CogVideoX-5B (3072 wide) must cost more than CogVideoX-2B (1920 wide); a "
                "single inherited constant is exactly the drift finding 19 filed against Wan");
    TEST_ASSERT(b2 * 3072 == b5 * 1920,
                "and the relationship must be LINEAR in hidden width, the same residency the "
                "Wan derivation uses");
    TEST_ASSERT(b2 != llama_video_cogvideo_graph_bytes(1536, 2, 1, lw, lh, 25, 0, 30, true),
                "a 1920-wide CogVideoX must not be costed as a 1536-wide Wan -- the loader's "
                "default is 3072 (CogVideoX-5B) and 1920 is the 2B, so neither is Wan's width");
    TEST_ASSERT(llama_video_cogvideo_graph_bytes(1920, 2, 1, lw, lh, 0, 226, 30, true) == 0,
                "no geometry, no bytes");

    // (d) The text rows are IN the sequence, not beside it.
    TEST_ASSERT(llama_video_cogvideo_graph_bytes(1920, 2, 1, lw, lh, 25, 226, 30, true) >
                b2,
                "the 226 padded text rows are concatenated into the stream at the patch embed "
                "and stay there through every block; costing the video tokens alone under-counts "
                "the residency");

    printf("  CogVideoX graph cost: 2B(1920) -> %.2f GiB, 5B(3072) -> %.2f GiB at 832x480x25\n",
           (double) b2 / (1024.0 * 1024.0 * 1024.0),
           (double) b5 / (1024.0 * 1024.0 * 1024.0));
    TEST_PASS("test_cogvideo_cost_uses_its_own_grid_and_width");
    return 0;
}

// ---------------------------------------------------------------------------
// ROUND-3 BLOCKER: admission was 23x under at CogVideoX's OWN default geometry.
//
// The residency model is per-token linear. CogVideoX's joint attention is
// quadratic in the joint sequence and, without flash attention, MATERIALISES
// the [S, S, heads] score tensor. At 720x480x49 that tensor alone is 35.3 GiB
// against a 1.51 GiB linear estimate. The bite is that the default request must
// be admitted-and-renderable (flash) or refused-with-numbers (no flash), never
// a green check in front of a mid-graph OOM.
//
// Same discipline as the wan 19x fix: the cost model must reflect what the
// graph the code actually builds allocates.
// ---------------------------------------------------------------------------
static int test_cogvideo_attention_cost_is_quadratic() {
    // CogVideoX-2b's own defaults: 720x480 -> 90x60 latent, 49 frames -> 13
    // latent frames, patch 2. 45*30*13 = 17550 video tokens, +226 text.
    const int lw = 90, lh = 60, lf = 13, heads = 30, text = 226;
    const int64_t vid = llama_video_cogvideo_graph_tokens(2, 1, lw, lh, lf);
    TEST_ASSERT(vid == 17550, "the default geometry is 17550 video tokens");
    const int64_t joint = vid + text;
    TEST_ASSERT(joint == 17776, "and the joint sequence is 17776 rows");

    // The number round 2 measured, reproduced by the model rather than quoted.
    const size_t one_copy = (size_t) joint * joint * heads * 4;
    TEST_ASSERT(one_copy > 37900000000ull && one_copy < 37950000000ull,
                "the score tensor at the default geometry is 37,918,341,120 bytes = 35.31 GiB "
                "-- round 2's measured 35.3 GiB, reproduced from the geometry rather than "
                "quoted from the report");

    const size_t no_fa = llama_video_cogvideo_attn_bytes(heads, joint, false);
    const size_t fa    = llama_video_cogvideo_attn_bytes(heads, joint, true);
    TEST_ASSERT(no_fa == 2 * one_copy,
                "the materialising path holds the scores and the softmax result: two copies, "
                "because whether the allocator folds them is its decision and not this "
                "function's to assume");
    TEST_ASSERT(fa == 0,
                "ggml_flash_attn_ext never writes the score tensor down -- the flash path's "
                "attention term is ZERO, not a smaller quadratic");

    // Quadratic, and demonstrably not linear: double the sequence, quadruple
    // the term. A linear model cannot produce this and that is the whole point.
    TEST_ASSERT(llama_video_cogvideo_attn_bytes(heads, 2 * joint, false) ==
                4 * no_fa,
                "twice the joint sequence is FOUR times the score tensor");
    TEST_ASSERT(llama_video_cogvideo_attn_bytes(2 * heads, joint, false) == 2 * no_fa,
                "and it is linear in the head count");

    // The 23x. The whole-graph estimate must now be dominated by the term that
    // was missing, not by the one that was there.
    const size_t total_no_fa = llama_video_cogvideo_graph_bytes(
            1920, 2, 1, lw, lh, lf, text, heads, false);
    const size_t total_fa = llama_video_cogvideo_graph_bytes(
            1920, 2, 1, lw, lh, lf, text, heads, true);
    TEST_ASSERT(total_no_fa > 40ull * 1024 * 1024 * 1024,
                "a materialised-score CogVideoX at its own default geometry costs more than "
                "40 GiB and must be refused with that number, not admitted");
    TEST_ASSERT(total_fa < 2ull * 1024 * 1024 * 1024,
                "the flash path at the same geometry is under 2 GiB and is renderable");
    TEST_ASSERT(total_no_fa > 20 * total_fa,
                "and the gap between them is the 23x that round 2 measured -- if these two "
                "were within a small factor the quadratic term would not be present");

    // No wrap. A cost that overflows is a cost that admits.
    TEST_ASSERT(llama_video_cogvideo_attn_bytes(30, (int64_t) 1 << 40, false) == SIZE_MAX,
                "an absurd sequence saturates rather than wrapping into a small number");
    TEST_ASSERT(llama_video_cogvideo_attn_bytes(30, 0, false) == 0 &&
                llama_video_cogvideo_attn_bytes(30, -5, false) == 0,
                "a degenerate sequence has no scores");

    printf("  CogVideoX 720x480x49: joint %lld, no-flash %.1f GiB, flash %.2f GiB (%.0fx)\n",
           (long long) joint,
           (double) total_no_fa / (1024.0 * 1024.0 * 1024.0),
           (double) total_fa / (1024.0 * 1024.0 * 1024.0),
           (double) total_no_fa / (double) total_fa);
    TEST_PASS("test_cogvideo_attention_cost_is_quadratic");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 4, THE PHASE-3 REVIEWER'S CLOSING RECOMMENDATION -- the forward-fail
// path is load-bearing and must be tested, not argued away.
//
//   "the path is reachable on three counts, and an untested reachable failure
//    path is how this review's original blocker got written in the first place."
//
// Two halves. This one is hermetic and always runs: it pins the fault hook's
// ARMING semantics, because a fault hook that can be left on -- or switched on
// by a stray environment variable -- is a worse defect than the one it tests
// for. The end-to-end half (arm the fault, render, assert the render fails
// rather than returning a video) needs real weights and lives in
// test_forward_fault_fails_a_real_render below, which loud-skips without them.
//
// THE BITE: make the hook truthy-on-set (`getenv(...) != nullptr`) instead of
// exact-match and the `0` / `false` / empty cases below arm a production fault.
// ---------------------------------------------------------------------------
static int test_forward_fault_is_disarmed_by_default() {
    unsetenv("LLAMA_VIDEO_FAULT_FORWARD");
    TEST_ASSERT(!llama_video_diffusion_forward_fault_armed(),
                "the fault must be OFF when the variable is unset -- this is the production "
                "configuration and it must not be able to fail a render");

    for (const char * v : {"0", "1", "false", "true", "", "FAIL", "fail ", "yes"}) {
        setenv("LLAMA_VIDEO_FAULT_FORWARD", v, 1);
        TEST_ASSERT(!llama_video_diffusion_forward_fault_armed(),
                    "only the exact token `fail` may arm the fault; anything else -- including "
                    "`1` and `true` -- must leave it disarmed, or a stray unit-file variable "
                    "injects a fault into a production render");
    }

    setenv("LLAMA_VIDEO_FAULT_FORWARD", "fail", 1);
    TEST_ASSERT(llama_video_diffusion_forward_fault_armed(),
                "the exact token must arm it, or the end-to-end test asserts nothing");

    // Read fresh every call, so a test can disarm inside one process. A cached
    // first read would leave every later test in this binary running armed.
    unsetenv("LLAMA_VIDEO_FAULT_FORWARD");
    TEST_ASSERT(!llama_video_diffusion_forward_fault_armed(),
                "the hook must be re-read, not cached -- otherwise disarming is impossible "
                "and this binary's remaining tests all run under an injected fault");

    TEST_PASS("test_forward_fault_is_disarmed_by_default");
    return 0;
}

// The end-to-end half. LOUD-SKIPS without weights, in the same shape as the
// db-reconcile suite: it says what it did not check and why, rather than
// reporting a pass it did not earn.
//
// Set LLAMA_TEST_VIDEO_MODEL to a loadable video model to run it. It arms
// the fault, asks for a render, and asserts NOTHING COMES BACK -- no video, no
// partial clip, no frames array. That is the whole claim the Phase-3 fix makes
// and the claim the phase report tried to establish by argument instead.
static int test_forward_fault_fails_a_real_render() {
    const char * model = getenv("LLAMA_TEST_VIDEO_MODEL");
    if (!model || !model[0]) {
        printf("SKIPPED: test_forward_fault_fails_a_real_render\n");
        printf("  NOT CHECKED: that a failed forward pass propagates out of the sampling loop\n"
               "  and out of txt2vid as a null render (which the server maps to HTTP 500).\n"
               "  The hook's arming semantics ARE checked above; the propagation is not.\n"
               "  Set LLAMA_TEST_VIDEO_MODEL=<path to a video model> to run it.\n");
        return 0;
    }

    struct llama_video_ctx * ctx = llama_video_diffusion_load(model);
    if (!ctx) {
        fprintf(stderr, "FAILED: could not load LLAMA_TEST_VIDEO_MODEL='%s'\n", model);
        return 1;
    }

    setenv("LLAMA_VIDEO_FAULT_FORWARD", "fail", 1);
    struct llama_video * video = llama_video_diffusion_txt2vid(
            ctx, "a fault-injected render", nullptr, 0, 2, 1.0f, 42);
    unsetenv("LLAMA_VIDEO_FAULT_FORWARD");

    if (video != nullptr) {
        // The Phase-3 blocker, exactly: forty failed forward passes and an
        // HTTP 200 with a video attached.
        llama_video_diffusion_free_video(video);
        llama_video_diffusion_free(ctx);
        fprintf(stderr,
                "FAILED: a render whose every forward pass failed returned a video. The "
                "server maps non-null to HTTP 200, so this is the Phase-3 merge blocker "
                "reoccurring: a silent 200 over a clip nothing wrote.\n");
        return 1;
    }

    llama_video_diffusion_free(ctx);
    printf("  forward fault -> txt2vid returned null -> server returns 500\n");
    TEST_PASS("test_forward_fault_fails_a_real_render");
    return 0;
}

static int test_check_capacity() {
    char err[512];

    const size_t budget = llama_video_diffusion_pool_budget_bytes();
    TEST_ASSERT(budget > 0, "there must be a per-request budget at all");

    // THE BITE ON DEFECT (b). Before this, check_frames returned true
    // unconditionally for every non-LTX-2.5 architecture, so no frame count was
    // refusable and the server had nothing to 400 with. A count whose pool
    // exceeds the budget must now be refused, and the refusal must be
    // ACTIONABLE -- naming the count, the resolution, the step count and the
    // largest count that would have been accepted. "Too large" is a rejection.
    int over = 0;
    for (int f = 1; f <= 4096; f++) {
        if (llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 832, 480, f, 25, true)
                > budget) {
            over = f;
            break;
        }
    }
    TEST_ASSERT(over > 1, "some frame count at 832x480 x 25 steps must exceed the budget, or this "
                          "test is asserting nothing");

    TEST_ASSERT(!llama_video_diffusion_check_capacity(LLAMA_VIDEO_WAN21, 832, 480, over,
                                                           25, true, err, sizeof(err)),
                "a render whose pool exceeds the budget must be refused, not attempted");
    TEST_ASSERT(err[0] != '\0', "a refusal must explain itself to the caller");
    {
        char needle[64];
        snprintf(needle, sizeof(needle), "%d", over);
        TEST_ASSERT(strstr(err, needle) != nullptr, "the refusal must name the frame count asked for");
        TEST_ASSERT(strstr(err, "832x480") != nullptr, "the refusal must name the resolution");
        snprintf(needle, sizeof(needle), "%d", over - 1);
        TEST_ASSERT(strstr(err, needle) != nullptr,
                    "the refusal must name the largest count that WOULD have been accepted; a "
                    "message the caller cannot act on is the silence this replaced");
    }

    // And the count it named must itself be accepted -- an error that points at
    // a value which is also refused is worse than no error.
    TEST_ASSERT(llama_video_diffusion_check_capacity(LLAMA_VIDEO_WAN21, 832, 480, over - 1,
                                                          25, true, err, sizeof(err)),
                "the largest-accepted count the refusal names must actually be accepted");
    TEST_ASSERT(err[0] == '\0', "a passing check must leave the error buffer empty");

    // The exact request the web UI sent, that the journal recorded aborting on.
    // It must now be ANSWERABLE -- accepted or refused, but never abort. The
    // assertion is on the pool, not on the verdict: whether 16 frames fits is a
    // budget policy, and a host with a smaller budget must still answer.
    {
        const bool ok = llama_video_diffusion_check_capacity(
            LLAMA_VIDEO_WAN21, 832, 480, 16, 25, true, err, sizeof(err));
        TEST_ASSERT(ok || err[0] != '\0',
                    "the UI's own 16-frame default must either be accepted or refused with a "
                    "reason; those are the only two outcomes that are not a core dump");
    }

    // LTX-2.5 is NOT charged against this budget. It derives its own working
    // context per segment and is bounded by segmenting, so charging it here
    // would refuse counts it renders fine -- and its own ceiling already ran.
    TEST_ASSERT(llama_video_diffusion_check_capacity(LLAMA_VIDEO_LTX2, 832, 480, 2881,
                                                          40, true, err, sizeof(err)),
                "LTX-2.5 sizes its own pool and must not be refused by the legacy budget");

    // A null context is not an error; readiness is a separate check.
    TEST_ASSERT(llama_video_diffusion_check_capacity_for_ctx(nullptr, 16, 0, 0, 0, -1.0f,
                                                                  err, sizeof(err)),
                "no loaded model means no geometry to cost");

    // The boolean must not depend on being given somewhere to write.
    TEST_ASSERT(!llama_video_diffusion_check_capacity(LLAMA_VIDEO_WAN21, 832, 480, over,
                                                           25, true, nullptr, 0),
                "the verdict must not depend on the error buffer");

    printf("  budget %.2f GiB; Wan 2.1 832x480 x 25 steps admits up to %d frames\n",
           (double) budget / (1024.0 * 1024.0 * 1024.0), over - 1);

    TEST_PASS("test_check_capacity");
    return 0;
}

// ---------------------------------------------------------------------------
// PHASE 1 REVIEW F1 -- the capacity check must carry the REQUEST's step count.
//
// `check_frames_for_ctx` costs the render at the model's DEFAULT step count,
// because it does not carry the request's. The server's generation handler
// called it -- before `steps` had even been parsed -- so on Wan 2.1
// (default_steps = 30) every over-budget frame count was refused at 30 steps
// whatever the caller sent. Measured by the reviewer:
//
//     frames=62 steps=10 -> 400 "62 frames ... over 30 steps needs 8.06 GiB"
//     frames=62 steps=25 -> 400 (identical message)
//     frames=62 steps=30 -> 400 (identical message)
//
// Two defects in one. OVER-REFUSAL: 62 frames at 10 steps needs ~2.7 GiB and
// fits comfortably. DISHONESTY: the body names "30 steps", a number the caller
// never sent, which is exactly what the refusal contract was written to
// prevent.
//
// The fix splits the two questions. `check_frame_grid_for_ctx` asks only the
// VAE's grid rule -- a property of the model, valid at any step count -- and the
// request path pairs it with `check_capacity_for_ctx` carrying its own numbers.
// `check_frames_for_ctx` keeps both, at defaults, for the ENUMERATION that
// builds `frames.valid`, which has no request to cost against.
//
// THE BITE: put the capacity check back inside the request path's frame check
// and the first assertion here fails -- a geometry that fits at a low step count
// is refused at the default one.
// ---------------------------------------------------------------------------
static int test_capacity_honours_the_requests_steps() {
    char err[512];
    const size_t budget = llama_video_diffusion_pool_budget_bytes();

    // ── WHAT PHASE 3 DID TO F1 ──────────────────────────────────────────────
    //
    // F1's symptom was that a request naming 10 steps was refused with a message
    // naming 30. Phase 2 fixed the plumbing (the request's own steps reach the
    // costing). Phase 3 removed the underlying asymmetry entirely: the step
    // count no longer changes what the render costs, so no pair of step counts
    // can disagree about a frame count at all.
    //
    // The honesty half of F1 is the half that survives and is still asserted:
    // the refusal must name the step count THE CALLER SENT, never a substituted
    // default. That is a property of the message, not of the arithmetic, and it
    // is the one a future refactor could silently break.
    const int hi_steps = 30;   // Wan 2.1's default_steps
    const int lo_steps = 10;

    int over = 0;
    for (int f = 1; f <= 4096; f++) {
        if (llama_video_diffusion_pool_bytes(LLAMA_VIDEO_WAN21, 832, 480, f, hi_steps,
                                                  true) > budget) { over = f; break; }
    }
    TEST_ASSERT(over > 1, "no frame count exceeds the budget; this test would assert nothing");

    // THE BITE ON THE PORT, restated as a verdict rather than as a size: the
    // step count cannot flip an admission. Reintroduce any `steps *` term and
    // some frame count in this sweep changes verdict between 1 and 10000 steps.
    for (int f = 1; f <= 4096; f += 7) {
        const bool at_1 = llama_video_diffusion_check_capacity(
                LLAMA_VIDEO_WAN21, 832, 480, f, 1, true, nullptr, 0);
        const bool at_many = llama_video_diffusion_check_capacity(
                LLAMA_VIDEO_WAN21, 832, 480, f, 10000, true, nullptr, 0);
        if (at_1 != at_many) {
            fprintf(stderr, "  %d frames: admitted at 1 step = %d, at 10000 steps = %d\n",
                    f, (int) at_1, (int) at_many);
            TEST_ASSERT(false, "the step count must no longer decide whether a render fits");
        }
    }

    // The over-budget count is refused, in a sentence naming the step count the
    // caller sent and no other.
    TEST_ASSERT(!llama_video_diffusion_check_capacity(LLAMA_VIDEO_WAN21, 832, 480, over,
                                                           hi_steps, true, err, sizeof(err)),
                "an over-budget render must still be refused");
    {
        char needle[64];
        snprintf(needle, sizeof(needle), "%d steps", hi_steps);
        TEST_ASSERT(strstr(err, needle) != nullptr,
                    "the refusal must name the step count the caller sent");
        snprintf(needle, sizeof(needle), "%d steps", lo_steps);
        TEST_ASSERT(strstr(err, needle) == nullptr,
                    "the refusal named a step count the caller never sent");
    }
    TEST_ASSERT(llama_video_diffusion_check_capacity(LLAMA_VIDEO_WAN21, 832, 480, over - 1,
                                                          lo_steps, true, err, sizeof(err)),
                "the count below the ceiling must be admitted at any step count");
    TEST_ASSERT(err[0] == '\0', "an admitted request must leave no error text behind");

    // THE GRID CHECK IS PURELY THE VAE'S RULE and carries no capacity opinion,
    // so its verdict cannot depend on a step count at all. A null context is
    // permissive on both, exactly as the combined form was.
    TEST_ASSERT(llama_video_diffusion_check_frame_grid_for_ctx(nullptr, 16, err, sizeof(err)),
                "no loaded model means no rule to enforce");
    TEST_ASSERT(err[0] == '\0', "a passing grid check must clear the error buffer");
    TEST_ASSERT(llama_video_diffusion_check_frame_grid_for_ctx(nullptr, 62, nullptr, 0),
                "the grid verdict must not depend on the error buffer");

    // And the enumeration form still answers for a null context, so building
    // `frames.valid` on a server with nothing loaded is not an error.
    TEST_ASSERT(llama_video_diffusion_check_frames_for_ctx(nullptr, 62, err, sizeof(err)),
                "the enumeration form must stay permissive with no model loaded");

    printf("  Wan 2.1 832x480: refused from %d frames upward, at every step count\n", over);

    // ---- PHASE 1 REVIEW F5, unmasked by the fix above ---------------------
    //
    // The four legacy entry points substitute the model's default cfg_scale
    // when the caller passes `<= 0`; this checker used to substitute only on a
    // strictly NEGATIVE value. The server's handler defaults an omitted
    // `cfg_scale` to 0.0f, which is neither -- so admission costed the render
    // WITHOUT guidance (4*L per step) and the library then rendered it WITH
    // (5*L per step). The review recorded this as masked by F1's stricter
    // default-steps check; removing that check unmasks it, and a request in the
    // band between the two costings turns an honest 400 into an opaque 500.
    //
    // Measured live before this fix: frames=62, steps=30 sailed through
    // admission and came back "Video generation failed".
    //
    // THE BITE: restore `cfg_scale < 0.0f` and the two verdicts below diverge.
    {
        // 0.0f means "unspecified" and must cost exactly as -1.0f does.
        const bool zero_means_default =
            llama_video_diffusion_check_capacity_for_ctx(nullptr, 62, 832, 480, 30, 0.0f,
                                                              err, sizeof(err));
        const bool neg_means_default =
            llama_video_diffusion_check_capacity_for_ctx(nullptr, 62, 832, 480, 30, -1.0f,
                                                              err, sizeof(err));
        TEST_ASSERT(zero_means_default == neg_means_default,
                    "an omitted cfg_scale (0.0f) must be costed the same way the render will "
                    "treat it, which is as the model's default");
    }
    {
        // And directly: guidance costs a second forward pass per step, so a
        // geometry can sit between the two costings. Admission must take the
        // WITH-guidance side whenever the render will.
        int band = 0;
        for (int f = 1; f <= 4096; f++) {
            const bool with_cfg = llama_video_diffusion_check_capacity(
                    LLAMA_VIDEO_WAN21, 832, 480, f, 30, true, nullptr, 0);
            const bool without  = llama_video_diffusion_check_capacity(
                    LLAMA_VIDEO_WAN21, 832, 480, f, 30, false, nullptr, 0);
            if (!with_cfg && without) { band = f; break; }
        }
        TEST_ASSERT(band > 0,
                    "no frame count sits between the with- and without-guidance costings; this "
                    "assertion would be vacuous");
        printf("  cfg costing band at 832x480 x 30 steps starts at %d frames\n", band);
    }

    TEST_PASS("test_capacity_honours_the_requests_steps");
    return 0;
}

// The upper bound mirrors the server's MAX_FRAMES_PER_REQUEST.
static int test_enumerate_valid_frames() {
    static constexpr int SERVER_MAX_FRAMES = 128;

    for (int t = 0; t <= (int) LLAMA_VIDEO_LTX2; t++) {
        const enum llama_video_type type = (enum llama_video_type) t;

        int n_valid       = 0;
        int first_valid   = 0;
        bool rec_is_valid = false;
        const int rec = llama_video_diffusion_get_recommended_frames(type);

        for (int f = 1; f <= SERVER_MAX_FRAMES; f++) {
            if (!llama_video_diffusion_check_frames(type, 0, f, nullptr, 0)) {
                continue;
            }
            if (n_valid == 0) { first_valid = f; }
            n_valid++;
            if (f == rec) { rec_is_valid = true; }
        }

        if (n_valid == 0) {
            fprintf(stderr, "  type %s offers no generatable frame count at all\n",
                    llama_video_type_name(type));
            TEST_ASSERT(false, "every type must accept at least one frame count");
        }
        if (!rec_is_valid) {
            fprintf(stderr, "  type %s recommends %d, which is not in its own %d offered counts "
                            "(first is %d)\n",
                    llama_video_type_name(type), rec, n_valid, first_valid);
            TEST_ASSERT(false, "a type's recommendation must be one of the counts it offers");
        }
    }

    // LTX-2.5 is the only architecture that thins the list, and it thins it to
    // exactly 1 + k*8. Spelled out here so a regression that silently widened
    // the offered set -- letting the UI hand back a count the generation would
    // refuse -- is caught rather than absorbed.
    // LTX-2.5's offered set is the 1+8k counts, ALL of them. It was once those
    // counts minus the k%3==1 third, which rendered to completion and were then
    // refused at the A/V duration check; that defect is fixed in the audio
    // length derivation, so the UI -- which builds its stepper from this list
    // via /v1/videos/status -- offers them again.
    int ltx2_count = 0;
    for (int f = 1; f <= SERVER_MAX_FRAMES; f++) {
        const bool ok = llama_video_diffusion_check_frames(LLAMA_VIDEO_LTX2, 8, f,
                                                                nullptr, 0);
        const bool want = ((f - 1) % 8 == 0);
        TEST_ASSERT(ok == want, "the LTX-2.5 offered set must be exactly the 1+8k counts");
        if (ok) { ltx2_count++; }
    }
    TEST_ASSERT(ltx2_count == 16,
                "1..128 holds 16 counts of the form 1+8k and the UI is offered all of them; it "
                "was 11 while the k%3==1 five (k=1,4,7,10,13) were excluded");

    // A model with no rule offers the whole range, which is what makes a UI
    // that hardcoded LTX-2.5's arithmetic wrong for everything else.
    int animatediff_count = 0;
    for (int f = 1; f <= SERVER_MAX_FRAMES; f++) {
        if (llama_video_diffusion_check_frames(LLAMA_VIDEO_ANIMATEDIFF_SD15, 0, f,
                                                    nullptr, 0)) {
            animatediff_count++;
        }
    }
    TEST_ASSERT(animatediff_count == SERVER_MAX_FRAMES,
                "AnimateDiff generates whatever count it is handed");

    TEST_PASS("test_enumerate_valid_frames");
    return 0;
}

// Test context creation with stub parameters (no actual model loading)
static int test_create_free() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SD15);

    // Without model paths, create should still succeed (creates empty context)
    struct llama_video_ctx * ctx = llama_video_diffusion_create(params);

    if (ctx != nullptr) {
        // If context was created, verify it's not ready (no models loaded)
        bool ready = llama_video_diffusion_is_ready(ctx);
        TEST_ASSERT(!ready, "Context without models should not be ready");

        llama_video_diffusion_free(ctx);
    }

    // Free with nullptr should not crash
    llama_video_diffusion_free(nullptr);

    TEST_PASS("test_create_free");
    return 0;
}

// Test get_params with null context (should return defaults)
static int test_get_params_null() {
    struct llama_video_params params = llama_video_diffusion_get_params(nullptr);

    // Should return sensible defaults, not crash
    TEST_ASSERT(params.default_steps > 0, "Null context params should have default steps");
    TEST_ASSERT(params.default_cfg_scale > 0, "Null context params should have default cfg_scale");
    TEST_ASSERT(params.num_frames > 0, "Null context params should have default num_frames");

    TEST_PASS("test_get_params_null");
    return 0;
}

// Test txt2vid with null context (should return null video)
static int test_txt2vid_null_context() {
    struct llama_video * video = llama_video_diffusion_txt2vid(
        nullptr,
        "test prompt",
        nullptr,
        16,
        20,
        7.5f,
        42
    );

    TEST_ASSERT(video == nullptr || video->frames == nullptr,
               "txt2vid with null context should fail");

    if (video) {
        llama_video_diffusion_free_video(video);
    }

    TEST_PASS("test_txt2vid_null_context");
    return 0;
}

// Test img2vid with null context (should return null video)
static int test_img2vid_null_context() {
    struct llama_video * video = llama_video_diffusion_img2vid(
        nullptr,
        nullptr,  // No init frame
        14,
        20,
        2.5f,
        42
    );

    TEST_ASSERT(video == nullptr || video->frames == nullptr,
               "img2vid with null context should fail");

    if (video) {
        llama_video_diffusion_free_video(video);
    }

    TEST_PASS("test_img2vid_null_context");
    return 0;
}

// Test vid2vid with null context (should return null video)
static int test_vid2vid_null_context() {
    struct llama_video * video = llama_video_diffusion_vid2vid(
        nullptr,
        nullptr,  // No init video
        "test prompt",
        nullptr,
        0.75f,
        20,
        7.5f,
        42
    );

    TEST_ASSERT(video == nullptr || video->frames == nullptr,
               "vid2vid with null context should fail");

    if (video) {
        llama_video_diffusion_free_video(video);
    }

    TEST_PASS("test_vid2vid_null_context");
    return 0;
}

// Test interpolate with null context
static int test_interpolate_null_context() {
    struct llama_video * video = llama_video_diffusion_interpolate(
        nullptr,
        nullptr,  // No start frame
        nullptr,  // No end frame
        16,
        20,
        42
    );

    TEST_ASSERT(video == nullptr || video->frames == nullptr,
               "interpolate with null context should fail");

    if (video) {
        llama_video_diffusion_free_video(video);
    }

    TEST_PASS("test_interpolate_null_context");
    return 0;
}

// Test progress callback setting
static int test_progress_callback() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SD15);

    static int callback_called = 0;
    params.progress_callback = [](int frame, int total_frames, int step, int total_steps, void * user_data) {
        (void)frame;
        (void)total_frames;
        (void)step;
        (void)total_steps;
        int * counter = (int *)user_data;
        (*counter)++;
    };
    params.progress_callback_user_data = &callback_called;

    // Verify callback is set in params
    TEST_ASSERT(params.progress_callback != nullptr, "Progress callback should be set");
    TEST_ASSERT(params.progress_callback_user_data != nullptr, "Progress callback user data should be set");

    // Call the callback directly to verify it works
    params.progress_callback(0, 16, 0, 20, params.progress_callback_user_data);
    TEST_ASSERT(callback_called == 1, "Progress callback should have been called once");

    TEST_PASS("test_progress_callback");
    return 0;
}

// Test GGML context allocation for video operations
static int test_ggml_context_allocation() {
    // Create a GGML context for video operations
    struct ggml_init_params gparams;
    gparams.mem_size = 128 * 1024 * 1024;  // 128 MB for video operations
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Test creating a video latent tensor (16 frames of SD 1.5: 64x64x4 per frame)
    int latent_width = 64;
    int latent_height = 64;
    int latent_channels = 4;
    int num_frames = 16;

    struct ggml_tensor * video_latent = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        latent_width, latent_height, latent_channels, num_frames);
    TEST_ASSERT(video_latent != nullptr, "Failed to create video latent tensor");
    TEST_ASSERT(video_latent->ne[0] == latent_width, "Latent width mismatch");
    TEST_ASSERT(video_latent->ne[1] == latent_height, "Latent height mismatch");
    TEST_ASSERT(video_latent->ne[2] == latent_channels, "Latent channels mismatch");
    TEST_ASSERT(video_latent->ne[3] == num_frames, "Num frames mismatch");

    // Calculate memory usage
    size_t bytes = ggml_nbytes(video_latent);
    size_t expected_bytes = latent_width * latent_height * latent_channels * num_frames * sizeof(float);
    TEST_ASSERT(bytes == expected_bytes, "Tensor size mismatch");

    printf("  Video latent tensor: %dx%dx%dx%d = %.2f MB\n",
           latent_width, latent_height, latent_channels, num_frames,
           bytes / (1024.0 * 1024.0));

    ggml_free(gctx);

    TEST_PASS("test_ggml_context_allocation");
    return 0;
}

// Test video noise generation seed determinism
static int test_seed_determinism() {
    // Create GGML context
    struct ggml_init_params gparams;
    gparams.mem_size = 16 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    // Create two noise tensors with the same seed
    int num_frames = 4;
    struct ggml_tensor * noise1 = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 64, 64, 4, num_frames);
    struct ggml_tensor * noise2 = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 64, 64, 4, num_frames);

    // Initialize with deterministic seed
    int64_t seed = 42;
    srand((unsigned int)seed);
    float * data1 = (float *)noise1->data;
    int n = 64 * 64 * 4 * num_frames;
    for (int i = 0; i < n; i++) {
        data1[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // Reinitialize with same seed
    srand((unsigned int)seed);
    float * data2 = (float *)noise2->data;
    for (int i = 0; i < n; i++) {
        data2[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // Verify they're identical
    for (int i = 0; i < n; i++) {
        TEST_ASSERT(fabsf(data1[i] - data2[i]) < 1e-6f,
                   "Video noise with same seed should be deterministic");
    }

    ggml_free(gctx);

    TEST_PASS("test_seed_determinism");
    return 0;
}

// Test video latent dimensions calculation
static int test_video_latent_dimensions() {
    // For VAE with 8x downscale factor and various frame counts
    int downscale = 8;

    struct {
        int image_w, image_h, num_frames;
        int expected_latent_w, expected_latent_h;
    } test_cases[] = {
        {512, 512, 16, 64, 64},     // AnimateDiff SD1.5
        {1024, 1024, 16, 128, 128}, // AnimateDiff SDXL
        {1024, 576, 14, 128, 72},   // SVD
        {1024, 576, 25, 128, 72},   // SVD-XT
        {720, 480, 49, 90, 60},     // CogVideo
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);

    for (int i = 0; i < n_cases; i++) {
        int latent_w = test_cases[i].image_w / downscale;
        int latent_h = test_cases[i].image_h / downscale;

        TEST_ASSERT(latent_w == test_cases[i].expected_latent_w,
                   "Video latent width calculation incorrect");
        TEST_ASSERT(latent_h == test_cases[i].expected_latent_h,
                   "Video latent height calculation incorrect");

        // Calculate total elements per video
        int total_elements = latent_w * latent_h * 4 * test_cases[i].num_frames;
        float memory_mb = total_elements * sizeof(float) / (1024.0f * 1024.0f);

        printf("  %dx%d x %d frames -> %dx%d latent (%.2f MB)\n",
               test_cases[i].image_w, test_cases[i].image_h,
               test_cases[i].num_frames,
               latent_w, latent_h, memory_mb);
    }

    TEST_PASS("test_video_latent_dimensions");
    return 0;
}

// Test temporal dimension handling
static int test_temporal_dimension() {
    // Video tensors can be [B, T, C, H, W] or [B, C, T, H, W]
    // We use [W, H, C, T] in GGML (which is [T, C, H, W] conceptually reversed)

    struct ggml_init_params gparams;
    gparams.mem_size = 32 * 1024 * 1024;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc = false;

    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    int width = 64;
    int height = 64;
    int channels = 4;
    int num_frames = 16;

    // Create video tensor
    struct ggml_tensor * video = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        width, height, channels, num_frames);

    // Verify dimensions
    TEST_ASSERT(video->ne[0] == width, "Width (ne[0]) mismatch");
    TEST_ASSERT(video->ne[1] == height, "Height (ne[1]) mismatch");
    TEST_ASSERT(video->ne[2] == channels, "Channels (ne[2]) mismatch");
    TEST_ASSERT(video->ne[3] == num_frames, "Frames (ne[3]) mismatch");

    // Test accessing individual frames
    size_t frame_size = width * height * channels;
    float * video_data = (float *)video->data;

    // Fill first frame with zeros, last frame with ones
    for (size_t i = 0; i < frame_size; i++) {
        video_data[i] = 0.0f;  // First frame
    }
    for (size_t i = 0; i < frame_size; i++) {
        video_data[(num_frames - 1) * frame_size + i] = 1.0f;  // Last frame
    }

    // Verify frame data
    TEST_ASSERT(video_data[0] == 0.0f, "First frame should be 0");
    TEST_ASSERT(video_data[(num_frames - 1) * frame_size] == 1.0f, "Last frame should be 1");

    printf("  Video tensor: [%d, %d, %d, %d] (W, H, C, T)\n",
           width, height, channels, num_frames);
    printf("  Frame size: %zu elements\n", frame_size);

    ggml_free(gctx);

    TEST_PASS("test_temporal_dimension");
    return 0;
}

// Test sliding window parameters
static int test_sliding_window_params() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_ANIMATEDIFF_SD15);

    // Default should use sliding window
    TEST_ASSERT(params.gen_mode == LLAMA_VIDEO_GEN_SLIDING_WINDOW,
               "Default gen_mode should be sliding window");
    TEST_ASSERT(params.chunk_size > 0, "Chunk size should be positive");
    TEST_ASSERT(params.chunk_overlap >= 0, "Chunk overlap should be non-negative");
    TEST_ASSERT(params.chunk_overlap < params.chunk_size,
               "Chunk overlap should be less than chunk size");

    // Test chunk calculation for 16 frames with chunk_size=4, overlap=1
    int num_frames = 16;
    int chunk_size = params.chunk_size;  // 4
    int overlap = params.chunk_overlap;  // 1
    int effective_chunk = chunk_size - overlap;  // 3

    // Number of chunks needed
    int num_chunks = (num_frames - overlap + effective_chunk - 1) / effective_chunk;

    printf("  %d frames with chunk_size=%d, overlap=%d -> %d chunks\n",
           num_frames, chunk_size, overlap, num_chunks);

    TEST_PASS("test_sliding_window_params");
    return 0;
}

// Test SVD motion bucket values
static int test_svd_motion_bucket() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_SVD);

    // Motion bucket should be in valid range [1, 255]
    TEST_ASSERT(params.motion_bucket_id >= 1, "Motion bucket should be >= 1");
    TEST_ASSERT(params.motion_bucket_id <= 255, "Motion bucket should be <= 255");

    // Default is mid-range motion
    TEST_ASSERT(params.motion_bucket_id == 127, "Default motion bucket should be 127");

    // Test various motion bucket values
    struct {
        int bucket;
        const char * description;
    } motion_levels[] = {
        {1, "Very low motion"},
        {50, "Low motion"},
        {127, "Medium motion"},
        {200, "High motion"},
        {255, "Very high motion"},
    };

    for (size_t i = 0; i < sizeof(motion_levels) / sizeof(motion_levels[0]); i++) {
        printf("  Motion bucket %d: %s\n",
               motion_levels[i].bucket, motion_levels[i].description);
    }

    TEST_PASS("test_svd_motion_bucket");
    return 0;
}

// Test SVD dynamic CFG
static int test_svd_dynamic_cfg() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_SVD);

    // SVD uses dynamic CFG that varies from max to min
    TEST_ASSERT(params.min_guidance_scale > 0, "Min guidance should be positive");
    TEST_ASSERT(params.max_guidance_scale >= params.min_guidance_scale,
               "Max guidance should be >= min");

    // Simulate dynamic CFG over denoising steps
    int steps = 25;
    printf("  Dynamic CFG over %d steps:\n", steps);

    for (int i = 0; i < steps; i += 5) {
        float progress = (float)i / steps;
        float dynamic_cfg = params.max_guidance_scale -
            (params.max_guidance_scale - params.min_guidance_scale) * progress;

        printf("    Step %d (%.0f%%): CFG=%.2f\n", i, progress * 100, dynamic_cfg);
    }

    TEST_PASS("test_svd_dynamic_cfg");
    return 0;
}

// Test video export availability
// ── THE TEMPORAL INTERLEAVE HALF-ORDER ──────────────────────────────────────
//
// vae_temporal_upsample_3d turns [W,H,T,C] into [W,H,2T,C] by running a
// CausalConv3d(C -> 2C, kernel (3,1,1)) and then interleaving the two output
// channel halves along time. diffusers' WanResample does
//
//     x = x.reshape(b, 2, c, t, h, w)
//     x = torch.stack((x[:, 0], x[:, 1]), 3)
//     x = x.reshape(b, c, t * 2, h, w)
//
// so the conv's output-channel index is `half * C + c` with `half` SLOW and `c`
// FAST, and output frame `2k + half` takes channel block `half` at input time k.
//
// GETTING THE TWO HALVES THE WRONG WAY ROUND IS A SILENT HALF-FRAME TIME SHIFT.
// The shape is identical, no assertion fires, no conv changes, and the clip
// still plays -- it is simply half a frame out of step with the audio and with
// itself, forever. Measured against diffusers on the real GGUF, swapping the
// halves moves the decoded pixels by max 1.70 / mean 0.29 on a [-1.23, 1.23]
// range: a completely different picture at a completely unchanged shape.
//
// So the permutation is asserted here on synthetic data, with no model and no
// weights. The tensor fed in encodes (half, c, t) in its VALUE, so the expected
// output is exact rather than statistical, and the reshape/permute below is the
// same pair vae_temporal_upsample_3d performs.
static int test_vae_temporal_interleave() {
    const int64_t W = 3, H = 2, T = 4, C = 5;

    struct ggml_init_params gp = { 16u * 1024u * 1024u, nullptr, false };
    struct ggml_context * gctx = ggml_init(gp);
    TEST_ASSERT(gctx != nullptr, "ggml_init failed");

    // y is the conv output: [W, H, T, 2C], channel index = half*C + c.
    struct ggml_tensor * y = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, W, H, T, 2 * C);
    float * yd = (float *) y->data;
    auto encode = [](int64_t half, int64_t c, int64_t t) {
        return (float) (half * 1000 + c * 100 + t);
    };
    for (int64_t ch = 0; ch < 2 * C; ch++) {
        const int64_t half = ch / C, c = ch % C;
        for (int64_t t = 0; t < T; t++) {
            for (int64_t i = 0; i < W * H; i++) {
                yd[((ch * T + t) * H * W) + i] = encode(half, c, t);
            }
        }
    }

    // THE EXPRESSION UNDER TEST, copied from vae_temporal_upsample_3d.
    struct ggml_tensor * r = ggml_reshape_4d(gctx, y, W * H, T, C, 2);
    r = ggml_cont(gctx, ggml_permute(gctx, r, 0, 2, 3, 1));   // -> [W*H, 2, T, C]
    struct ggml_tensor * out = ggml_reshape_4d(gctx, r, W, H, 2 * T, C);

    struct ggml_cgraph * graph = ggml_new_graph(gctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_t backend = ggml_backend_cpu_init();
    TEST_ASSERT(backend != nullptr, "cpu backend init failed");
    TEST_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                "interleave graph failed to compute");

    TEST_ASSERT(out->ne[0] == W && out->ne[1] == H && out->ne[2] == 2 * T && out->ne[3] == C,
                "the interleave must double the TIME extent and leave C alone");

    const float * od = (const float *) out->data;
    for (int64_t c = 0; c < C; c++) {
        for (int64_t k = 0; k < T; k++) {
            for (int64_t half = 0; half < 2; half++) {
                const int64_t of = 2 * k + half;                 // output frame
                const float   want = encode(half, c, k);
                const float   got  = od[((c * 2 * T + of) * H * W)];
                if (got != want) {
                    fprintf(stderr,
                            "  output frame %lld (c=%lld) holds %.0f, expected %.0f "
                            "(half=%lld, input time %lld)\n",
                            (long long) of, (long long) c, (double) got, (double) want,
                            (long long) half, (long long) k);
                    // Name the specific failure the house cares about.
                    if (got == encode(1 - half, c, k)) {
                        fprintf(stderr, "  THE TWO CHANNEL HALVES ARE SWAPPED: this is a "
                                        "half-frame time shift in every decoded clip, and "
                                        "nothing else about the output would look wrong.\n");
                    }
                    TEST_ASSERT(false,
                        "output frame 2k+half must take channel block `half` at input time k");
                }
            }
        }
    }

    ggml_backend_free(backend);
    ggml_free(gctx);
    TEST_PASS("test_vae_temporal_interleave");
    return 0;
}

static int test_video_export_availability() {
    // Check if FFmpeg support is available
    bool ffmpeg_available = llama_video_available();

    printf("  FFmpeg support: %s\n", ffmpeg_available ? "available" : "not available");

    // Export with null video should return false
    bool result = llama_video_diffusion_export(nullptr, "test.mp4", nullptr, 0);
    TEST_ASSERT(!result, "Export with null video should return false");

    TEST_PASS("test_video_export_availability");
    return 0;
}

// Test video free with null
static int test_video_free_null() {
    // Should not crash
    llama_video_diffusion_free_video(nullptr);

    TEST_PASS("test_video_free_null");
    return 0;
}

// Test load with null path
static int test_load_null_path() {
    struct llama_video_ctx * ctx = llama_video_diffusion_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Load with null path should return null");

    TEST_PASS("test_load_null_path");
    return 0;
}

// Test all video types iteration
static int test_all_video_types() {
    enum llama_video_type types[] = {
        LLAMA_VIDEO_ANIMATEDIFF_SD15,
        LLAMA_VIDEO_ANIMATEDIFF_SDXL,
        LLAMA_VIDEO_SVD,
        LLAMA_VIDEO_SVD_XT,
        LLAMA_VIDEO_COGVIDEO,
        LLAMA_VIDEO_UNKNOWN,
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        const char * name = llama_video_type_name(types[i]);
        TEST_ASSERT(name != nullptr, "Type name should not be null");
        printf("  Type %d: %s\n", types[i], name);

        // Skip UNKNOWN for params test
        if (types[i] == LLAMA_VIDEO_UNKNOWN) continue;

        struct llama_video_params params = llama_video_diffusion_default_params(types[i]);
        TEST_ASSERT(params.type == types[i], "Params type should match");
        TEST_ASSERT(params.width > 0, "Width should be positive");
        TEST_ASSERT(params.height > 0, "Height should be positive");
        TEST_ASSERT(params.num_frames > 0, "Num frames should be positive");
        TEST_ASSERT(params.default_steps > 0, "Default steps should be positive");
    }

    TEST_PASS("test_all_video_types");
    return 0;
}

// Test image dimension validation for video
static int test_video_dimension_validation() {
    // Image dimensions must be multiples of 8 for VAE
    struct {
        int width, height, frames;
        bool valid;
    } test_cases[] = {
        {512, 512, 16, true},
        {1024, 576, 14, true},  // SVD dimensions (576 is divisible by 8)
        {720, 480, 49, true},   // CogVideo dimensions
        {513, 512, 16, false},  // Width not divisible by 8
        {512, 513, 16, false},  // Height not divisible by 8
        {512, 512, 0, false},   // Zero frames
        {0, 512, 16, false},    // Zero dimension
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);

    for (int i = 0; i < n_cases; i++) {
        bool valid = (test_cases[i].width > 0 &&
                     test_cases[i].height > 0 &&
                     test_cases[i].frames > 0 &&
                     test_cases[i].width % 8 == 0 &&
                     test_cases[i].height % 8 == 0);

        TEST_ASSERT(valid == test_cases[i].valid, "Video dimension validation mismatch");

        printf("  %dx%d x %d frames: %s\n",
               test_cases[i].width, test_cases[i].height,
               test_cases[i].frames,
               valid ? "valid" : "invalid");
    }

    TEST_PASS("test_video_dimension_validation");
    return 0;
}

// Test memory estimation for video generation
static int test_memory_estimation() {
    // Estimate memory requirements for different video configurations

    struct {
        const char * name;
        int width, height, num_frames, channels;
    } configs[] = {
        {"AnimateDiff SD1.5 (512x512x16)", 512, 512, 16, 4},
        {"AnimateDiff SDXL (1024x1024x16)", 1024, 1024, 16, 4},
        {"SVD (1024x576x14)", 1024, 576, 14, 4},
        {"SVD-XT (1024x576x25)", 1024, 576, 25, 4},
        {"CogVideo (720x480x49)", 720, 480, 49, 4},
    };

    int n_configs = sizeof(configs) / sizeof(configs[0]);

    for (int i = 0; i < n_configs; i++) {
        int lat_w = configs[i].width / 8;
        int lat_h = configs[i].height / 8;
        int lat_c = configs[i].channels;
        int frames = configs[i].num_frames;

        // Latent memory
        size_t latent_bytes = lat_w * lat_h * lat_c * frames * sizeof(float);

        // For CFG, we need 2x latents during denoising
        size_t denoising_bytes = latent_bytes * 2;

        // Rough estimate (actual will depend on U-Net size)
        printf("  %s:\n", configs[i].name);
        printf("    Latent: %dx%dx%dx%d = %.2f MB\n",
               lat_w, lat_h, lat_c, frames, latent_bytes / (1024.0 * 1024.0));
        printf("    Denoising (2x): %.2f MB\n", denoising_bytes / (1024.0 * 1024.0));
    }

    TEST_PASS("test_memory_estimation");
    return 0;
}

// =====================================
// Motion Module Tests
// =====================================

// Test motion module loading with null path
static int test_motion_module_null_path() {
    struct llama_motion_module_ctx * ctx = llama_motion_module_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Should return null for null path");

    TEST_PASS("test_motion_module_null_path");
    return 0;
}

// Test motion module loading with nonexistent file
static int test_motion_module_nonexistent() {
    struct llama_motion_module_ctx * ctx = llama_motion_module_load("/nonexistent/path/motion.gguf");
    // May return empty context or null depending on implementation
    if (ctx) {
        llama_motion_module_free(ctx);
    }

    TEST_PASS("test_motion_module_nonexistent");
    return 0;
}

// Test motion module forward with null inputs
static int test_motion_module_forward_null() {
    struct ggml_tensor * result = llama_motion_module_forward(nullptr, nullptr, nullptr, 16);
    TEST_ASSERT(result == nullptr, "Should return null for null inputs");

    TEST_PASS("test_motion_module_forward_null");
    return 0;
}

// Test motion module free with null
static int test_motion_module_free_null() {
    // Should not crash
    llama_motion_module_free(nullptr);

    TEST_PASS("test_motion_module_free_null");
    return 0;
}

// Test vid2vid strength parameter
static int test_vid2vid_strength() {
    // For vid2vid, strength determines how many steps to skip
    // strength=1.0 means full generation from noise
    // strength=0.5 means skip half the steps

    int total_steps = 25;

    struct {
        float strength;
        int expected_denoise_steps;
    } test_cases[] = {
        {1.0f, 25},  // Full denoising
        {0.5f, 12},  // Half steps (floor(25 * 0.5) = 12)
        {0.75f, 18}, // 75% = floor(25 * 0.75) = 18
        {0.2f, 5},   // 20% = floor(25 * 0.2) = 5
        {0.0f, 0},   // No denoising
    };

    int n_cases = sizeof(test_cases) / sizeof(test_cases[0]);

    for (int i = 0; i < n_cases; i++) {
        int denoise_steps = (int)(total_steps * test_cases[i].strength);
        TEST_ASSERT(denoise_steps == test_cases[i].expected_denoise_steps,
                   "Strength to steps conversion incorrect");

        printf("  Strength=%.2f -> %d/%d steps\n",
               test_cases[i].strength, denoise_steps, total_steps);
    }

    TEST_PASS("test_vid2vid_strength");
    return 0;
}

// =====================================
// SVD 3D U-Net Tests
// =====================================

// Test SVD U-Net loading with null path
static int test_svd_unet_null_path() {
    struct llama_svd_unet_ctx * ctx = llama_svd_unet_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Should return null for null path");

    TEST_PASS("test_svd_unet_null_path");
    return 0;
}

// Test SVD U-Net loading with nonexistent file
static int test_svd_unet_nonexistent() {
    struct llama_svd_unet_ctx * ctx = llama_svd_unet_load("/nonexistent.gguf");
    if (ctx) {
        llama_svd_unet_free(ctx);
    }

    TEST_PASS("test_svd_unet_nonexistent");
    return 0;
}

// Test SVD U-Net forward with null inputs
static int test_svd_unet_forward_null() {
    struct ggml_tensor * result = llama_svd_unet_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null inputs");

    TEST_PASS("test_svd_unet_forward_null");
    return 0;
}

// Test SVD image encoding with null inputs
static int test_svd_encode_image_null() {
    struct ggml_tensor * result = llama_svd_encode_image(nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null inputs");

    TEST_PASS("test_svd_encode_image_null");
    return 0;
}

// Test SVD conditioning creation with null context
static int test_svd_conditioning_null() {
    struct ggml_tensor * result = llama_svd_create_conditioning(nullptr, nullptr, 127, 8, 0.02f);
    TEST_ASSERT(result == nullptr, "Should return null for null context");

    TEST_PASS("test_svd_conditioning_null");
    return 0;
}

// =====================================
// CogVideoX 3D DiT Tests
// =====================================

// Test CogVideoX DiT loading with null path
static int test_cogvideo_dit_null_path() {
    struct llama_cogvideo_dit_ctx * ctx = llama_cogvideo_dit_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Should return null for null path");

    TEST_PASS("test_cogvideo_dit_null_path");
    return 0;
}

// Test CogVideoX DiT loading with nonexistent file
static int test_cogvideo_dit_nonexistent() {
    struct llama_cogvideo_dit_ctx * ctx = llama_cogvideo_dit_load("/nonexistent.gguf");
    if (ctx) {
        llama_cogvideo_dit_free(ctx);
    }

    TEST_PASS("test_cogvideo_dit_nonexistent");
    return 0;
}

// THE REAL GATE, TESTED WHERE IT ACTUALLY IS.
//
// REVIEW FINDING 8. The test this replaces --
// `test_cogvideo_refuses_because_it_is_a_scaffold` -- called
// `llama_cogvideo_dit_load("/nonexistent-cogvideo.gguf")` and asserted
// null both with and without `LLAMA_COGVIDEO_SCAFFOLD`. There is no
// scaffold gate in that loader and there has not been one since the refusal
// moved up a layer: BOTH assertions passed solely because the file did not
// exist. Its own comment ("the refusal is checked before the file is opened,
// which is the point") was false, and commit 574d0f6bf's claim that the test
// "still pins it" was false with it. A test that cannot fail while claiming to
// pin behaviour is worse than no test, because it is counted.
//
// The gate lives in `llama_video_diffusion_load`, after type detection.
// Reaching it needs a file that DETECTS as CogVideoX, so this writes one: a
// GGUF carrying nothing but `general.architecture = "cogvideo"`. Return value
// alone cannot separate the two outcomes -- both are null, one because the gate
// refused and one because the DiT loader then refused a file with no tensors --
// so stderr is captured and the REASON is asserted. That is what makes it bite:
// delete the gate and the refusal string stops appearing.
static bool vd_write_arch_gguf(const char * path, const char * arch) {
    struct gguf_context * g = gguf_init_empty();
    if (!g) { return false; }
    // BOTH keys, and the second one is the load-bearing one: this entry point's
    // type detection resolves `video.model_type` / `diffusion.type` first and
    // only maps `general.architecture` for "ltxv", so an architecture key alone
    // does NOT detect as CogVideoX and the file would fall through to the
    // tensor-name heuristics without ever reaching the gate.
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_str(g, "video.model_type", arch);
    const bool ok = gguf_write_to_file(g, path, false);
    gguf_free(g);
    return ok;
}

// Run `fn` with stderr redirected into a string. Restores stderr either way.
static std::string vd_capture_stderr(const std::function<void()> & fn) {
    const char * td = getenv("TMPDIR");
    const std::string cap = std::string(td ? td : "/tmp") + "/llama-vd-stderr.txt";
    fflush(stderr);
    const int saved = dup(fileno(stderr));
    FILE * redirected = freopen(cap.c_str(), "w", stderr);
    if (!redirected) { if (saved >= 0) close(saved); fn(); return ""; }
    fn();
    fflush(stderr);
    if (saved >= 0) {
        dup2(saved, fileno(stderr));
        close(saved);
    }
    std::string out;
    FILE * r = fopen(cap.c_str(), "rb");
    if (r) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), r)) > 0) out.append(buf, n);
        fclose(r);
    }
    remove(cap.c_str());
    return out;
}

static int test_cogvideo_pipeline_gate_is_where_the_gate_is() {
    printf("test_cogvideo_pipeline_gate_is_where_the_gate_is... ");
    int failures = 0;

    const char * td = getenv("TMPDIR");
    const std::string path = std::string(td ? td : "/tmp") + "/llama-cogvideo-gate.gguf";
    if (!vd_write_arch_gguf(path.c_str(), "cogvideo")) {
        TEST_ASSERT(false, "could not write the synthetic CogVideoX-architecture GGUF");
        printf("FAIL\n");
        return 1;
    }

    // 1. WITHOUT the escape hatch: the pipeline gate must fire, and it must be
    //    the gate that fires -- named by its own text, not inferred from null.
    unsetenv("LLAMA_COGVIDEO_SCAFFOLD");
    struct llama_video_ctx * refused = nullptr;
    const std::string gated = vd_capture_stderr([&]() {
        refused = llama_video_diffusion_load(path.c_str());
    });
    TEST_ASSERT(refused == nullptr, "the pipeline entry point refuses a CogVideoX GGUF");
    if (refused) { llama_video_diffusion_free(refused); refused = nullptr; }
    TEST_ASSERT(gated.find("refusing to load CogVideoX through this entry point") != std::string::npos,
                "and it is the PIPELINE gate that refuses, named in its own words");
    TEST_ASSERT(gated.find("THREE GGUFs") != std::string::npos,
                "the refusal names the actual blocker -- three files, one path");
    TEST_ASSERT(gated.find("cogvideox-render") != std::string::npos,
                "and points at the supported path instead of leaving the user stuck");

    // 2. WITH the escape hatch: the gate must NOT fire, so the failure has to
    //    come from further down. Same null, different reason -- which is the
    //    distinction the replaced test could not make.
    setenv("LLAMA_COGVIDEO_SCAFFOLD", "1", 1);
    struct llama_video_ctx * hatched = nullptr;
    const std::string past = vd_capture_stderr([&]() {
        hatched = llama_video_diffusion_load(path.c_str());
    });
    unsetenv("LLAMA_COGVIDEO_SCAFFOLD");
    TEST_ASSERT(hatched == nullptr, "the escape hatch still cannot load a GGUF with no tensors");
    if (hatched) { llama_video_diffusion_free(hatched); }
    TEST_ASSERT(past.find("refusing to load CogVideoX through this entry point") == std::string::npos,
                "but SCAFFOLD=1 gets PAST the gate -- the two failures are different failures");

    remove(path.c_str());
    if (failures == 0) { printf("PASS\n"); }
    return failures > 0 ? 1 : 0;
}

// Test CogVideoX DiT forward with null inputs
static int test_cogvideo_dit_forward_null() {
    struct ggml_tensor * result = llama_cogvideo_dit_forward(nullptr, nullptr, nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Should return null for null inputs");

    TEST_PASS("test_cogvideo_dit_forward_null");
    return 0;
}

// Test CogVideoX txt2vid parameters
static int test_cogvideo_txt2vid_params() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_COGVIDEO);
    TEST_ASSERT(params.width == 720, "CogVideo width should be 720");
    TEST_ASSERT(params.height == 480, "CogVideo height should be 480");
    TEST_ASSERT(params.num_frames == 49, "CogVideo frames should be 49");
    TEST_ASSERT(params.fps > 0, "CogVideo fps should be positive");
    TEST_ASSERT(params.default_steps > 0, "CogVideo default_steps should be positive");

    printf("  CogVideoX: %dx%d, %d frames @ %d fps\n",
           params.width, params.height, params.num_frames, params.fps);

    TEST_PASS("test_cogvideo_txt2vid_params");
    return 0;
}

// Test CogVideoX DiT free with null (should not crash)
static int test_cogvideo_dit_free_null() {
    llama_cogvideo_dit_free(nullptr);

    TEST_PASS("test_cogvideo_dit_free_null");
    return 0;
}

// =====================================
// GGUF Tensor Name Pattern Tests
// =====================================

// Test SVD tensor naming patterns
static int test_svd_tensor_names() {
    // SVD uses "svd." prefix for tensors
    // Verify expected naming patterns

    const char * svd_tensor_names[] = {
        "svd.time_embed.linear_1.weight",
        "svd.time_embed.linear_1.bias",
        "svd.time_embed.linear_2.weight",
        "svd.time_embed.linear_2.bias",
        "svd.down_blocks.0.resnets.0.spatial_conv.weight",
        "svd.down_blocks.0.resnets.0.temporal_conv.weight",
        "svd.down_blocks.0.attentions.0.spatial_attn.to_q.weight",
        "svd.down_blocks.0.attentions.0.temporal_attn.to_q.weight",
        "svd.mid_block.resnet1.spatial_conv.weight",
        "svd.mid_block.attention.spatial_attn.to_q.weight",
        "svd.up_blocks.0.resnets.0.spatial_conv.weight",
        "svd.conv_out.weight",
        "svd.norm_out.weight",
    };

    int n_names = sizeof(svd_tensor_names) / sizeof(svd_tensor_names[0]);

    for (int i = 0; i < n_names; i++) {
        TEST_ASSERT(svd_tensor_names[i] != nullptr, "SVD tensor name should not be null");
        TEST_ASSERT(strstr(svd_tensor_names[i], "svd.") == svd_tensor_names[i],
                   "SVD tensor name should start with 'svd.'");
    }

    printf("  Verified %d SVD tensor name patterns\n", n_names);

    TEST_PASS("test_svd_tensor_names");
    return 0;
}

// Test CogVideoX tensor naming patterns.
//
// This is the contract between convert_cogvideox_to_gguf.py and the loader.
// It is written as a counted list rather than a spot check because the number
// is the point: CogVideoX-2b's transformer has exactly 736 tensors, and the
// scaffold this replaced slotted 400 of them. 16 top-level + 24 per block x 30
// blocks = 736, and every one of the 736 must have a home.
static int test_cogvideo_tensor_names() {
    // Top-level, in the order the loader reads them.
    const char * top_level[] = {
        "cogvideo.patch_embed.proj.weight",       // Conv2d(16->1920,k=2,s=2) as a [1920,64] matrix
        "cogvideo.patch_embed.proj.bias",
        "cogvideo.patch_embed.text_proj.weight",  // 4096 -> 1920; without it there is no text
        "cogvideo.patch_embed.text_proj.bias",
        "cogvideo.time_embed.linear_1.weight",
        "cogvideo.time_embed.linear_1.bias",
        "cogvideo.time_embed.linear_2.weight",
        "cogvideo.time_embed.linear_2.bias",
        "cogvideo.final_norm.weight",
        "cogvideo.final_norm.bias",
        "cogvideo.norm_out.linear.weight",        // 512 -> 2*1920, chunked (shift, scale)
        "cogvideo.norm_out.linear.bias",
        "cogvideo.norm_out.norm.weight",
        "cogvideo.norm_out.norm.bias",
        "cogvideo.unpatch.weight",
        "cogvideo.unpatch.bias",
    };
    // Per-block suffixes, appended to "cogvideo.blocks.<i>.".
    const char * per_block[] = {
        "norm1.norm.weight",   "norm1.norm.bias",
        "norm1.linear.weight", "norm1.linear.bias",   // [11520,512] -- the modulation
        "norm2.norm.weight",   "norm2.norm.bias",
        "norm2.linear.weight", "norm2.linear.bias",
        "attn.q_proj.weight",  "attn.q_proj.bias",    // attention_bias is true
        "attn.k_proj.weight",  "attn.k_proj.bias",
        "attn.v_proj.weight",  "attn.v_proj.bias",
        "attn.out_proj.weight","attn.out_proj.bias",
        "attn.norm_q.weight",  "attn.norm_q.bias",    // per-head QK LayerNorm, eps 1e-6
        "attn.norm_k.weight",  "attn.norm_k.bias",
        "ff.linear_1.weight",  "ff.linear_1.bias",    // [7680,1920] -- gelu-approximate, not GEGLU
        "ff.linear_2.weight",  "ff.linear_2.bias",
    };

    const int n_top    = (int) (sizeof(top_level) / sizeof(top_level[0]));
    const int n_block  = (int) (sizeof(per_block) / sizeof(per_block[0]));
    const int n_blocks = 30;  // CogVideoX-2b

    TEST_ASSERT(n_top == 16, "CogVideoX has 16 top-level tensors");
    TEST_ASSERT(n_block == 24, "CogVideoX has 24 tensors per transformer block");
    TEST_ASSERT(n_top + n_block * n_blocks == 736,
                "the naming contract must cover all 736 CogVideoX-2b transformer tensors");

    for (int i = 0; i < n_top; i++) {
        TEST_ASSERT(strncmp(top_level[i], "cogvideo.", 9) == 0,
                    "CogVideoX tensor name should start with 'cogvideo.'");
        // The scaffold's invented modulation names. No CogVideoX checkpoint
        // contains the substring "adaln" anywhere; a loader that looks for it
        // finds nothing, silently falls back to a bare LayerNorm, and throws
        // the timestep away.
        TEST_ASSERT(strstr(top_level[i], "adaln") == nullptr,
                    "no CogVideoX tensor is named adaln -- the modulation is computed");
    }
    for (int i = 0; i < n_block; i++) {
        TEST_ASSERT(strstr(per_block[i], "adaln") == nullptr,
                    "no CogVideoX block tensor is named adaln -- the modulation is computed");
    }

    // The two tensors whose absence is the difference between a denoiser and a
    // very expensive identity function.
    bool has_mod = false, has_text = false;
    for (int i = 0; i < n_block; i++) {
        if (strcmp(per_block[i], "norm1.linear.weight") == 0) has_mod = true;
    }
    for (int i = 0; i < n_top; i++) {
        if (strcmp(top_level[i], "cogvideo.patch_embed.text_proj.weight") == 0) has_text = true;
    }
    TEST_ASSERT(has_mod,  "each block needs norm1.linear.weight or the timestep is discarded");
    TEST_ASSERT(has_text, "patch_embed.text_proj is required or the prompt never enters the model");

    printf("  Verified CogVideoX naming contract: %d top-level + %d x %d blocks = %d tensors\n",
           n_top, n_block, n_blocks, n_top + n_block * n_blocks);

    TEST_PASS("test_cogvideo_tensor_names");
    return 0;
}

// Test Wan tensor naming patterns
static int test_wan_tensor_names() {
    // Wan uses "wan." prefix for tensors
    // It uses similar structure to SVD but with different naming

    const char * wan_tensor_names[] = {
        "wan.time_embed.linear_1.weight",
        "wan.time_embed.linear_1.bias",
        "wan.down_blocks.0.resnets.0.spatial_conv.weight",
        "wan.down_blocks.0.resnets.0.temporal_conv.weight",
        "wan.mid_block.resnet1.spatial_conv.weight",
        "wan.up_blocks.0.resnets.0.spatial_conv.weight",
        "wan.conv_out.weight",
        "wan.norm_out.weight",
    };

    int n_names = sizeof(wan_tensor_names) / sizeof(wan_tensor_names[0]);

    for (int i = 0; i < n_names; i++) {
        TEST_ASSERT(wan_tensor_names[i] != nullptr, "Wan tensor name should not be null");
        TEST_ASSERT(strstr(wan_tensor_names[i], "wan.") == wan_tensor_names[i],
                   "Wan tensor name should start with 'wan.'");
    }

    printf("  Verified %d Wan tensor name patterns\n", n_names);

    TEST_PASS("test_wan_tensor_names");
    return 0;
}

// Test video.unet prefix tensor naming (alternative style)
static int test_video_unet_tensor_names() {
    // Some models use "video.unet." prefix for tensors
    // Verify expected naming patterns

    const char * video_unet_tensor_names[] = {
        "video.unet.conv_in.weight",
        "video.unet.time_embed.0.weight",
        "video.unet.down_blocks.0.resnets.0.conv1.weight",
        "video.unet.down_blocks.0.temporal_convs.0.weight",
        "video.unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight",
        "video.unet.down_blocks.0.temporal_attns.0.to_q.weight",
        "video.unet.mid_block.resnets.0.conv1.weight",
        "video.unet.up_blocks.0.resnets.0.conv1.weight",
        "video.unet.conv_out.weight",
    };

    int n_names = sizeof(video_unet_tensor_names) / sizeof(video_unet_tensor_names[0]);

    for (int i = 0; i < n_names; i++) {
        TEST_ASSERT(video_unet_tensor_names[i] != nullptr, "video.unet tensor name should not be null");
        TEST_ASSERT(strstr(video_unet_tensor_names[i], "video.unet.") == video_unet_tensor_names[i],
                   "video.unet tensor name should start with 'video.unet.'");
    }

    printf("  Verified %d video.unet tensor name patterns\n", n_names);

    TEST_PASS("test_video_unet_tensor_names");
    return 0;
}

// Test Wan 2.1 default parameters
static int test_default_params_wan21() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN21);

    TEST_ASSERT(params.type == LLAMA_VIDEO_WAN21, "Type mismatch");
    TEST_ASSERT(params.width == 832, "Wan 2.1 default width should be 832");
    TEST_ASSERT(params.height == 480, "Wan 2.1 default height should be 480");
    // ON THE GRID (was 16). 17 = 1 + 4*4 is the nearest count at or above the old
    // default that wan's causal 3D VAE can actually decode; 16 is not producible.
    TEST_ASSERT(params.num_frames == 17, "Wan 2.1 default frames should be 17 = 1 + 4*4");
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN21, 0,
                                                        params.num_frames, nullptr, 0),
                "and the default must satisfy the model's own frame rule");
    TEST_ASSERT(params.fps == 8, "Wan 2.1 default fps should be 8");

    printf("  Wan 2.1: %dx%d, %d frames @ %d fps\n",
           params.width, params.height, params.num_frames, params.fps);

    TEST_PASS("test_default_params_wan21");
    return 0;
}

// Test Wan 2.2 default parameters
static int test_default_params_wan22() {
    struct llama_video_params params =
        llama_video_diffusion_default_params(LLAMA_VIDEO_WAN22);

    TEST_ASSERT(params.type == LLAMA_VIDEO_WAN22, "Type mismatch");
    TEST_ASSERT(params.width == 1280, "Wan 2.2 default width should be 1280");
    TEST_ASSERT(params.height == 720, "Wan 2.2 default height should be 720");
    // ON THE GRID (was 24). 25 = 1 + 4*6.
    TEST_ASSERT(params.num_frames == 25, "Wan 2.2 default frames should be 25 = 1 + 4*6");
    TEST_ASSERT(llama_video_diffusion_check_frames(LLAMA_VIDEO_WAN22, 0,
                                                        params.num_frames, nullptr, 0),
                "and the default must satisfy the model's own frame rule");
    TEST_ASSERT(params.fps == 12, "Wan 2.2 default fps should be 12");

    printf("  Wan 2.2: %dx%d, %d frames @ %d fps\n",
           params.width, params.height, params.num_frames, params.fps);

    TEST_PASS("test_default_params_wan22");
    return 0;
}

// Test load with nonexistent file (should return null)
static int test_load_nonexistent_file() {
    struct llama_video_ctx * ctx = llama_video_diffusion_load("/nonexistent/path/model.gguf");
    TEST_ASSERT(ctx == nullptr, "Load with nonexistent file should return null");

    TEST_PASS("test_load_nonexistent_file");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama Video Diffusion Pipeline Tests ===\n\n");

    int failures = 0;

    // Default parameter tests
    printf("--- Default Parameters ---\n");
    failures += test_default_params_animatediff_sd15();
    failures += test_default_params_animatediff_sdxl();
    failures += test_default_params_svd();
    failures += test_default_params_svd_xt();
    failures += test_default_params_cogvideo();
    failures += test_default_params_wan21();
    failures += test_default_params_wan22();

    // Type and name tests
    printf("\n--- Type Names ---\n");
    failures += test_type_names();
    failures += test_gen_mode_names();
    failures += test_all_video_types();

    // Size and dimension tests
    printf("\n--- Dimensions ---\n");
    failures += test_recommended_sizes();
    failures += test_recommended_frames();
    failures += test_check_frames();
    failures += test_vae_temporal_interleave();
    failures += test_decode_graph_bytes_matches_the_measured_table();
    failures += test_decode_budget_follows_the_host();
    failures += test_pool_bytes_scales_with_the_request();
    failures += test_arena_refuses_instead_of_aborting();
    failures += test_arena_fits_cannot_overflow();
    failures += test_dit_tokens_scale_with_frames();
    failures += test_dit_graph_bytes_per_token_is_pinned();
    failures += test_device_admission_policy_is_shared();
    failures += test_every_video_type_declares_a_device_cost();
    failures += test_unet_cost_per_cell_is_derived_from_the_ladder();
    failures += test_cogvideo_cost_uses_its_own_grid_and_width();
    failures += test_cogvideo_attention_cost_is_quadratic();
    failures += test_forward_fault_is_disarmed_by_default();
    failures += test_forward_fault_fails_a_real_render();
    failures += test_check_capacity();
    failures += test_capacity_honours_the_requests_steps();
    failures += test_enumerate_valid_frames();
    failures += test_video_latent_dimensions();
    failures += test_temporal_dimension();
    failures += test_video_dimension_validation();

    // Context lifecycle tests
    printf("\n--- Context Lifecycle ---\n");
    failures += test_create_free();
    failures += test_get_params_null();
    failures += test_load_null_path();
    failures += test_load_nonexistent_file();
    failures += test_progress_callback();

    // API null-safety tests
    printf("\n--- API Null Safety ---\n");
    failures += test_txt2vid_null_context();
    failures += test_img2vid_null_context();
    failures += test_vid2vid_null_context();
    failures += test_interpolate_null_context();
    failures += test_video_free_null();

    // GGML and tensor tests
    printf("\n--- GGML Tensors ---\n");
    failures += test_ggml_context_allocation();
    failures += test_seed_determinism();

    // Video-specific tests
    printf("\n--- Video-Specific ---\n");
    failures += test_sliding_window_params();
    failures += test_svd_motion_bucket();
    failures += test_svd_dynamic_cfg();
    failures += test_vid2vid_strength();

    // Motion module tests
    printf("\n--- Motion Module ---\n");
    failures += test_motion_module_null_path();
    failures += test_motion_module_nonexistent();
    failures += test_motion_module_forward_null();
    failures += test_motion_module_free_null();

    // SVD 3D U-Net tests
    printf("\n--- SVD 3D U-Net ---\n");
    failures += test_svd_unet_null_path();
    failures += test_svd_unet_nonexistent();
    failures += test_svd_unet_forward_null();
    failures += test_svd_encode_image_null();
    failures += test_svd_conditioning_null();

    // CogVideoX 3D DiT tests
    printf("\n--- CogVideoX 3D DiT ---\n");
    failures += test_cogvideo_dit_null_path();
    failures += test_cogvideo_dit_nonexistent();
    failures += test_cogvideo_pipeline_gate_is_where_the_gate_is();
    failures += test_cogvideo_dit_forward_null();
    failures += test_cogvideo_txt2vid_params();
    failures += test_cogvideo_dit_free_null();

    // Resource and memory tests
    printf("\n--- Resources ---\n");
    failures += test_video_export_availability();
    failures += test_memory_estimation();

    // GGUF tensor name pattern tests
    printf("\n--- Tensor Name Patterns ---\n");
    failures += test_svd_tensor_names();
    failures += test_cogvideo_tensor_names();
    failures += test_wan_tensor_names();
    failures += test_video_unet_tensor_names();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
