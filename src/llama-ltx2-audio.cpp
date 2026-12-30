// LTX-2.5 audio decode chain: latent -> log-mel -> 16 kHz PCM -> 48 kHz PCM.
//
// WHY THIS IS NOT "A VAE DECODE TO WAVEFORM"
//
// The plan for Task 8 said, in as many words, "Audio is a VAE decode to
// waveform, not a mel vocoder -- do not build a vocoder." The weights say
// otherwise and the weights govern. ltx2-audio-vae-bf16.gguf holds 1,329
// tensors: 102 `audio_vae.*` and 1,227 `vocoder.*`. `audio_vae.decoder.conv_out`
// is a 2-D conv emitting TWO channels of a 64-bin spectrogram -- not samples --
// and the rest of the file is an STFT basis, a mel basis and two BigVGAN
// generators with anti-aliased snake activations. The chain implemented here:
//
//   latent [128, T]
//     -> audio VAE decoder      stereo log-mel   [2 x 64, T]
//     -> BigVGAN `vocoder`      16 kHz stereo PCM, T * 160 frames
//     -> stored-basis mel       [2 x 64, 2T+1]
//     -> BWE generator          48 kHz HIGH-BAND residual
//     -> 3x interpolation of the 16 kHz PCM + that residual
//
// GEOMETRY comes from KV that convert_ltx2_to_gguf.py derives from the
// checkpoint's own config (safetensors header metadata key "config") and
// checks against the weight shapes. Nothing here invents a default.
//
// THREE THINGS THE CONFIG DOES NOT STATE, settled by measurement rather than
// assumed. tests/ltx2-audio-reference.py reproduces every number.
//
//  1. IMAGE LAYOUT. `causality_axis: "height"` fixes the layout as
//     [B, C, H=time, W=mel]: causal (k-1, 0) padding on H, zero (k/2, k/2) on
//     W, and BOTH axes resampled by 2 per level. Run through the VAE's own
//     encode->decode of a real log-mel: this reconstructs at corr +0.9691,
//     mel-axis-only at +0.9664 and every other layout/padding/axis combination
//     at <= +0.8204. The latent is z_channels * mel_latent_bins = 8 * 16 = 128
//     wide -- exactly the transformer's `audio_out_channels` -- under both
//     resampling readings, since time is orthogonal to the width. The
//     checkpoint's ddconfig says `downsample_time: false` and it is NOT
//     followed; see aud_upsample_2x and ltx2_audio_temporal_compression.
//
//  2. SNAKE IS LOG-SCALE. BigVGAN's SnakeBeta has an `alpha_logscale` flag.
//     This checkpoint's alpha/beta are centred on zero and take both signs --
//     the `init zeros, exp() applied` signature; without the exp, 1/(beta+eps)
//     goes negative for most channels. Measured: vocoder(mel) reproduces its
//     own input mel at corr +0.8575 with the exp and +0.6786 without.
//
//  3. THE BWE GENERATOR IS A RESIDUAL. 0.02% of its output energy sits below
//     1 kHz and 75.6% above 8 kHz: it synthesises only the band a 16 kHz
//     signal does not have. Used as a full-band decoder it discards the entire
//     low band while still passing every shape and finiteness assertion, which
//     is why `ltx2.audio.bwe.is_residual` is carried in KV rather than implied.
//
// LAYOUT CONVENTION. 1-D activations are [T, C] with time fastest, which is
// ggml_conv_1d's `b: [N, IC, T]`. The VAE's 2-D activations are [W=mel,
// H=time, C, 1], which is ggml_conv_2d's `b: [N, IC, IH, IW]`.

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// The stored resample filters are 12 taps at ratio 2. Both numbers are baked
// into the polyphase decomposition below (ltx2_audio_build_up_kernel), so the
// loader refuses anything else rather than silently mis-deriving a kernel.
static const int LTX2_AUDIO_RESAMPLE_K     = 12;
static const int LTX2_AUDIO_RESAMPLE_RATIO = 2;

// ---------------------------------------------------------------------------
// Graph primitives
// ---------------------------------------------------------------------------

static struct ggml_tensor * aud_f32(struct ggml_context * ctx, struct ggml_tensor * t) {
    if (t && t->type != GGML_TYPE_F32) {
        return ggml_cast(ctx, t, GGML_TYPE_F32);
    }
    return t;
}

// Request exact full-FP32 tiled matmul on Vulkan (`matmul_f32_f32_exact`)
// without colliding with GGML_HINT_SRC0_IS_HADAMARD (= 1 in op_params[1]).
// ggml_mul_mat_get_exact checks `op_params[1] != 0`, while every backend's
// FWHT path checks `op_params[1] == GGML_HINT_SRC0_IS_HADAMARD (1)`, so
// value 2 selects exact FP32 tiles on Vulkan and is safely ignored by CPU,
// CUDA, and Metal.
static void aud_set_exact_f32_matmul(struct ggml_tensor * t) {
    if (!t || t->op != GGML_OP_MUL_MAT) { return; }
    ggml_prec_set_acc(t, GGML_PREC_F32);
    t->op_params[1] = 2;
}

struct ggml_tensor * ltx2_audio_pad_replicate(
    struct ggml_context * ctx, struct ggml_tensor * x, int left, int right
) {
    if (!x || (left <= 0 && right <= 0)) { return x; }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    const int64_t T = x->ne[0], C = x->ne[1];

    struct ggml_tensor * out = x;
    if (left > 0) {
        struct ggml_tensor * first = ggml_cont(ctx, ggml_view_2d(ctx, x, 1, C, x->nb[1], 0));
        struct ggml_tensor * blk   = (left == 1) ? first : ggml_repeat_4d(ctx, first, left, C, 1, 1);
        out = ggml_concat(ctx, blk, out, 0);
    }
    if (right > 0) {
        struct ggml_tensor * last = ggml_cont(ctx, ggml_view_2d(ctx, x, 1, C, x->nb[1],
                                                                (size_t) (T - 1) * x->nb[0]));
        struct ggml_tensor * blk  = (right == 1) ? last : ggml_repeat_4d(ctx, last, right, C, 1, 1);
        out = ggml_concat(ctx, out, blk, 0);
    }
    return out;
}

// conv1d over [T, IC] with a [K, IC, OC] kernel. This is ggml_conv_1d's body
// with TWO changes: the im2col buffer is F32 rather than the hardcoded F16,
// and ggml_mul_mat_set_exact(r, true) selects full FP32 exact tiles on Vulkan
// (eliminating FP16 operand staging noise).
static struct ggml_tensor * aud_conv1d(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w, struct ggml_tensor * b, int s0, int p0, int d0
) {
    if (!x || !w) { return nullptr; }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    w = aud_f32(ctx, w);
    struct ggml_tensor * x3 = ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1], 1);
    struct ggml_tensor * im = ggml_im2col(ctx, w, x3, s0, 0, p0, 0, d0, 0, false, GGML_TYPE_F32);
    struct ggml_tensor * r  = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im, im->ne[0], im->ne[1] * im->ne[2]),
        ggml_reshape_2d(ctx, w,  w->ne[0] * w->ne[1], w->ne[2]));   // [OW, OC]
    aud_set_exact_f32_matmul(r);
    if (b) {
        r = ggml_add(ctx, r, ggml_reshape_2d(ctx, aud_f32(ctx, b), 1, ggml_nelements(b)));
    }
    return r;
}

// conv1d with ONE kernel shared by every channel -- the anti-alias resamplers
// and the STFT. Carrying the channels as the im2col BATCH keeps the cost at
// K*OW*C instead of the C^2 a full conv would pay. `w` is [K, 1, OC]; the
// result is [OC*OW, C] with OC fastest, which is exactly the polyphase
// interleave the 2x upsampler needs.
static struct ggml_tensor * aud_conv1d_shared(
    struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * w, int s0, int p0
) {
    if (!x || !w) { return nullptr; }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    w = aud_f32(ctx, w);
    const int64_t C  = x->ne[1];
    const int64_t OC = w->ne[2];
    struct ggml_tensor * x3 = ggml_reshape_3d(ctx, x, x->ne[0], 1, C);
    struct ggml_tensor * im = ggml_im2col(ctx, w, x3, s0, 0, p0, 0, 1, 0, false, GGML_TYPE_F32);
    const int64_t OW = im->ne[1];
    struct ggml_tensor * r = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im, im->ne[0], im->ne[1] * im->ne[2]),
        ggml_reshape_2d(ctx, w,  w->ne[0] * w->ne[1], w->ne[2]));   // [OW*C, OC]
    aud_set_exact_f32_matmul(r);
    if (OC == 1) {
        return ggml_reshape_2d(ctx, r, OW, C);
    }
    r = ggml_reshape_3d(ctx, r, OW, C, OC);
    r = ggml_cont(ctx, ggml_permute(ctx, r, 1, 2, 0, 3));           // [OC, OW, C]
    return ggml_reshape_2d(ctx, r, OC * OW, C);
}

struct ggml_tensor * ltx2_audio_build_up_kernel(
    struct ggml_context * ctx, const float * filt, int k
) {
    if (!ctx || !filt || k != LTX2_AUDIO_RESAMPLE_K) {
        fprintf(stderr, "ltx2_audio_build_up_kernel: k=%d; only %d is derived here "
                        "(the polyphase offsets below are specific to it)\n",
                k, LTX2_AUDIO_RESAMPLE_K);
        return nullptr;
    }
    // alias-free-torch's UpSample1d is replicate-pad(5,5) -> ratio *
    // conv_transpose1d(stride 2) -> trim(15, 15). Written out, output sample
    // 2t+j reads a 7-wide window of the input starting at t-3, so the whole
    // thing is ONE stride-1 conv with a [7, 1, 2] kernel over a replicate-
    // padded (3, 3) input. See the derivation in task-8b-report.md.
    const int K = k / 2 + 1;                       // 7
    struct ggml_tensor * up = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 2);
    float * d = (float *) up->data;
    for (int i = 0; i < K * 2; i++) { d[i] = 0.0f; }
    for (int q = 0; q < k / 2; q++) {
        d[0 * K + q]       = (float) LTX2_AUDIO_RESAMPLE_RATIO * filt[k - 1 - 2 * q];
        d[1 * K + (q + 1)] = (float) LTX2_AUDIO_RESAMPLE_RATIO * filt[k - 2 - 2 * q];
    }
    return up;
}

struct ggml_tensor * ltx2_audio_antialias_up(
    struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * up_kernel
) {
    if (!x || !up_kernel) { return nullptr; }
    struct ggml_tensor * xr = ltx2_audio_pad_replicate(ctx, x, 3, 3);
    return aud_conv1d_shared(ctx, xr, up_kernel, 1, 0);
}

struct ggml_tensor * ltx2_audio_antialias_down(
    struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * filt
) {
    if (!x || !filt) { return nullptr; }
    const int k = (int) filt->ne[0];
    // LowPassFilter1d: replicate-pad (k/2 - 1, k/2) then stride-`ratio` conv.
    struct ggml_tensor * xr = ltx2_audio_pad_replicate(ctx, x, k / 2 - 1, k / 2);
    return aud_conv1d_shared(ctx, xr, filt, LTX2_AUDIO_RESAMPLE_RATIO, 0);
}

struct ggml_tensor * ltx2_audio_snake_beta(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * alpha, struct ggml_tensor * beta, int logscale
) {
    if (!x || !alpha || !beta) { return nullptr; }
    struct ggml_tensor * a = ggml_reshape_2d(ctx, aud_f32(ctx, alpha), 1, ggml_nelements(alpha));
    struct ggml_tensor * b = ggml_reshape_2d(ctx, aud_f32(ctx, beta),  1, ggml_nelements(beta));
    if (logscale) {
        a = ggml_exp(ctx, a);
        b = ggml_exp(ctx, b);
    }
    struct ggml_tensor * s = ggml_sin(ctx, ggml_mul(ctx, x, a));
    // The 1e-9 is BigVGAN's own guard; with logscale on, b = exp(beta) > 0 and
    // it never bites, but it is kept so the two branches differ only in exp().
    return ggml_add(ctx, x, ggml_div(ctx, ggml_sqr(ctx, s),
                                     ggml_scale_bias(ctx, b, 1.0f, 1e-9f)));
}

// GEMM + parallel col2im_1d ConvTranspose1d using a pre-transposed [Cin, K*Cout]
// F32 weight matrix. Supported natively on Vulkan, CUDA, Metal, and CPU,
// replacing the single-workgroup-per-channel conv_transpose_1d shader with a
// full tiled GEMM + parallel gather-scatter (and built-in symmetric pad trim).
static struct ggml_tensor * aud_conv_transpose_1d_ex(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w_t, struct ggml_tensor * b,
    int64_t K, int64_t Cout, int stride, int pad
) {
    if (!x || !w_t || stride < 1 || pad < 0 || K < 1 || Cout < 1) { return nullptr; }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    const int64_t L_in  = x->ne[0];
    const int64_t L_raw = (L_in - 1) * (int64_t) stride + K;
    const int64_t L_out = L_raw - 2 * (int64_t) pad;
    if (L_out <= 0) {
        fprintf(stderr, "ltx2_audio_conv_transpose_1d: padding %d trims away the whole "
                        "%lld-sample result\n", pad, (long long) L_raw);
        return nullptr;
    }
    struct ggml_tensor * x_t  = ggml_cont(ctx, ggml_transpose(ctx, x)); // [Cin, L_in]
    struct ggml_tensor * cols = ggml_mul_mat(ctx, w_t, x_t);            // [K*Cout, L_in]
    aud_set_exact_f32_matmul(cols);
    struct ggml_tensor * y    = ggml_col2im_1d(ctx, cols, stride, (int) Cout, pad); // [L_out, Cout]
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, aud_f32(ctx, b), 1, ggml_nelements(b)));
    }
    return y;
}

struct ggml_tensor * ltx2_audio_conv_transpose_1d(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w, struct ggml_tensor * b, int stride, int pad
) {
    if (!x || !w) { return nullptr; }
    struct ggml_tensor * wf = aud_f32(ctx, w);
    const int64_t K    = wf->ne[0];
    const int64_t Cout = wf->ne[1];
    const int64_t Cin  = wf->ne[2];
    if (!ggml_is_contiguous(wf)) { wf = ggml_cont(ctx, wf); }
    struct ggml_tensor * w_t = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, wf, K * Cout, Cin)));
    return aud_conv_transpose_1d_ex(ctx, x, w_t, b, K, Cout, stride, pad);
}

// 2-D conv on [W=mel, H=time, C, 1]: CAUSAL (k-1, 0) along H, zeros along W.
// Lowered explicitly with F32 im2col + exact F32 mul_mat (ggml_conv_2d hardcodes
// F16 im2col for F32 weights, which introduces ~2e-3 noise on Vulkan).
static struct ggml_tensor * aud_conv2d_causal(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w, struct ggml_tensor * b, int causal_h
) {
    if (!x || !w) { return nullptr; }
    const int kw = (int) w->ne[0], kh = (int) w->ne[1];
    const int ph_top = causal_h ? (kh - 1) : (kh - 1) / 2;
    const int ph_bot = causal_h ? 0        : (kh - 1) / 2;
    if (kw > 1 || kh > 1) {
        x = ggml_pad_ext(ctx, x, kw / 2, kw / 2, ph_top, ph_bot, 0, 0, 0, 0);
    }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    struct ggml_tensor * wf = aud_f32(ctx, w);
    struct ggml_tensor * im = ggml_im2col(ctx, wf, x, 1, 1, 0, 0, 1, 1, true, GGML_TYPE_F32);
    struct ggml_tensor * y  = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(ctx, im, im->ne[0], im->ne[3] * im->ne[2] * im->ne[1]),
        ggml_reshape_2d(ctx, wf, wf->ne[0] * wf->ne[1] * wf->ne[2], wf->ne[3]));
    aud_set_exact_f32_matmul(y);
    y = ggml_reshape_4d(ctx, y, im->ne[1], im->ne[2], im->ne[3], wf->ne[3]);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 1, 3, 2));
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_4d(ctx, aud_f32(ctx, b), 1, 1, ggml_nelements(b), 1));
    }
    return y;
}

// pixel_norm over the channel axis of [W, H, C, 1]; parameter-free, which is
// why this checkpoint carries no norm weights at all.
static struct ggml_tensor * aud_pixel_norm(struct ggml_context * ctx, struct ggml_tensor * x,
                                           float eps) {
    struct ggml_tensor * p = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // [C, W, H, 1]
    p = ggml_rms_norm(ctx, p, eps);
    return ggml_cont(ctx, ggml_permute(ctx, p, 2, 0, 1, 3));                    // [W, H, C, 1]
}

// Nearest 2x on BOTH axes, exactly (not an interpolate op): duplicate each mel
// column and each time row. This is `F.interpolate(scale_factor=2.0)` in
// LTX2AudioUpsample, which takes a scalar and therefore resamples time as well
// as mel.
//
// The checkpoint's ddconfig says `downsample_time: false` and this code used to
// believe it, resampling the mel axis alone. That key is not what the weights
// want. Scored by the VAE's own encode->decode reconstruction of a real log-mel
// (`tests/ltx2-audio-reference.py --sweep`), resample=(2,2) wins at +0.9691
// against mel-only's +0.9664 and <= +0.8204 for everything else, and it emits
// the SAME 128-wide latent (z_channels 8 x mel_latent 16) -- the time axis is
// orthogonal to the latent width, which is what the converter's original
// rejection of downsample_time got wrong. Decisively, only 4x time compression
// reconciles the transformer's audio RoPE clock with the decoder's: the
// reference derives BOTH the audio latent rate and the RoPE's audio scale
// factor from one constant (`audio_latents_per_second = sampling_rate /
// hop_length / scale_factors[0]`, LTX2AudioVideoRotaryPosEmbed.__init__), so a
// time-preserving VAE and audio_scale_factor=4 cannot both be true.
static struct ggml_tensor * aud_upsample_2x(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2];
    // Keep H and C in separate dimensions [ne2=H, ne3=C] rather than folding
    // H*C into ne2 so CUDA concat grid dimensions never exceed 65535 even on
    // multi-minute clips.
    // mel axis: [W, H, C] -> [2W, H, C]
    struct ggml_tensor * r = ggml_reshape_4d(ctx, x, 1, W, H, C);
    r = ggml_concat(ctx, r, r, 0);                                   // [2, W, H, C]
    r = ggml_reshape_4d(ctx, ggml_cont(ctx, r), 2 * W, H, C, 1);
    // time axis: [2W, H, C] -> [2W, 2H, C].
    struct ggml_tensor * s = ggml_reshape_4d(ctx, r, 2 * W, 1, H, C);
    s = ggml_concat(ctx, s, s, 1);                                   // [2W, 2, H, C]
    return ggml_reshape_4d(ctx, ggml_cont(ctx, s), 2 * W, 2 * H, C, 1);
}

// LTX2AudioUpsample with causality_axis="height" drops the first time row after
// the conv (`x[:, :, 1:, :]`): the nearest-2x emitted a frame the causal conv
// cannot legitimately have seen. Over the decoder's two upsample levels this
// takes T -> 4T - 3, which is exactly LTX2AudioDecoder.forward's own
// `max(frames * LATENT_DOWNSAMPLE_FACTOR - (LATENT_DOWNSAMPLE_FACTOR - 1), 1)`.
static struct ggml_tensor * aud_drop_first_row(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2];
    if (H <= 1) { return x; }
    struct ggml_tensor * v = ggml_view_4d(ctx, x, W, H - 1, C, 1,
                                          x->nb[1], x->nb[2], x->nb[3], x->nb[1]);
    return ggml_cont(ctx, v);
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

namespace {

struct aud_conv_w {
    struct ggml_tensor * w   = nullptr;
    struct ggml_tensor * b   = nullptr;
    struct ggml_tensor * w_t = nullptr;     // pre-transposed [Cin, K*Cout] F32 for ConvTranspose1d
    int64_t k    = 0;
    int64_t cout = 0;
};

struct aud_res_w {
    aud_conv_w c1, c2, nin;
    bool has_nin = false;
};

struct aud_act_w {
    struct ggml_tensor * alpha     = nullptr;
    struct ggml_tensor * beta      = nullptr;
    struct ggml_tensor * filt      = nullptr;   // the DownSample1d lowpass, as stored / F32
    struct ggml_tensor * a_eff     = nullptr;   // precomputed [1, C] F32: logscale ? exp(alpha) : alpha
    struct ggml_tensor * inv_b_eff = nullptr;   // precomputed [1, C] F32: 1 / ((logscale ? exp(beta) : beta) + 1e-9)
};

struct aud_amp_w {                          // one AMPBlock1
    int kernel = 0;
    std::vector<int> dil;
    std::vector<aud_conv_w> c1, c2;
    std::vector<aud_act_w>  a1, a2;
};

struct aud_gen_w {                          // one BigVGAN generator
    aud_conv_w conv_pre, conv_post;
    std::vector<aud_conv_w> ups;
    std::vector<int> rates, ukern, rkern, rdil;
    std::vector<aud_amp_w> rb;
    aud_act_w act_post;
    int use_tanh = 0, use_bias = 0;
    int apply_act_post = 1;         // ltx2.audio.<tag>.apply_final_activation
    int config_apply_act_post = 1;  // ...config_apply_final_activation
    int initial_channels = 0;
};

struct aud_source {
    std::unordered_map<std::string, struct ggml_tensor *> byname;
    std::set<std::string> used;
    std::string first_error;

    void fail(const std::string & m) { if (first_error.empty()) { first_error = m; } }

    struct ggml_tensor * find(const std::string & n) {
        auto it = byname.find(n);
        return it == byname.end() ? nullptr : it->second;
    }
    struct ggml_tensor * claim(const std::string & n) {
        struct ggml_tensor * t = find(n);
        if (!t) { fail("missing tensor \"" + n + "\""); return nullptr; }
        used.insert(n);
        return t;
    }
    bool shape(struct ggml_tensor * t, const std::string & n, std::vector<int64_t> want) {
        char buf[512];
        for (size_t i = 0; i < want.size(); i++) {
            if (t->ne[i] != want[i]) {
                snprintf(buf, sizeof(buf),
                         "tensor \"%s\" has ne = [%lld,%lld,%lld,%lld]; dimension %zu should be %lld",
                         n.c_str(), (long long) t->ne[0], (long long) t->ne[1],
                         (long long) t->ne[2], (long long) t->ne[3], i, (long long) want[i]);
                fail(buf);
                return false;
            }
        }
        return true;
    }
    // A 1-D conv weight/bias pair, PyTorch [OC, IC, K] -> GGUF ne [K, IC, OC].
    bool conv1d(aud_conv_w & out, const std::string & p, int64_t ic, int64_t oc, int64_t k,
                bool with_bias = true) {
        struct ggml_tensor * w = claim(p + ".weight");
        if (!w || !shape(w, p + ".weight", { k, ic, oc })) { return false; }
        out.w = w;
        if (with_bias) {
            struct ggml_tensor * b = claim(p + ".bias");
            if (!b || !shape(b, p + ".bias", { oc })) { return false; }
            out.b = b;
        } else if (find(p + ".bias")) {
            fail("tensor \"" + p + ".bias\" exists but the config says use_bias_at_final is false");
            return false;
        }
        return true;
    }
    // ConvTranspose1d, PyTorch [Cin, Cout, K] -> GGUF ne [K, Cout, Cin].
    bool convT1d(aud_conv_w & out, const std::string & p, int64_t cin, int64_t cout, int64_t k) {
        struct ggml_tensor * w = claim(p + ".weight");
        struct ggml_tensor * b = claim(p + ".bias");
        if (!w || !b) { return false; }
        if (!shape(w, p + ".weight", { k, cout, cin })) { return false; }
        if (!shape(b, p + ".bias", { cout })) { return false; }
        out.w = w; out.b = b;
        return true;
    }
    // A 2-D conv under a causal wrapper: `<p>.conv.weight`, [OC,IC,KH,KW] ->
    // GGUF ne [KW, KH, IC, OC].
    bool conv2d(aud_conv_w & out, const std::string & p, int64_t ic, int64_t oc, int64_t k) {
        struct ggml_tensor * w = claim(p + ".conv.weight");
        struct ggml_tensor * b = claim(p + ".conv.bias");
        if (!w || !b) { return false; }
        if (!shape(w, p + ".conv.weight", { k, k, ic, oc })) { return false; }
        if (!shape(b, p + ".conv.bias", { oc })) { return false; }
        out.w = w; out.b = b;
        return true;
    }
};

}  // namespace

struct ltx2_audio_vae {
    struct ggml_context * ctx_w     = nullptr;
    struct ggml_context * ctx_f32   = nullptr;   // pre-widened F32 decode weights + derived kernels (uploaded once to GPU)
    struct ggml_context * ctx_extra = nullptr;   // legacy / unused when ctx_f32 holds derived tensors
    struct gguf_context * gguf      = nullptr;

    struct ltx2_audio_config cfg = {};

    int n_tensors      = 0;
    int n_tensors_used = 0;
    int n_threads      = 4;
    int latent_space   = LTX2_LATENT_UNSET;   // no default -- see the header
    int bwe_on         = -1;                  // ditto

    // audio VAE decoder
    aud_conv_w vae_conv_in, vae_conv_out;
    aud_res_w  vae_mid1, vae_mid2;
    std::vector<std::vector<aud_res_w>> vae_up;      // [level][block]
    std::vector<aud_conv_w>             vae_up_conv; // [level], null at level 0

    aud_gen_w voc, bwe;

    struct ggml_tensor * mel_basis     = nullptr;   // ne [n_freq, n_mels]
    struct ggml_tensor * stft_basis    = nullptr;   // ne [n_fft, 1, 2*n_freq]
    struct ggml_tensor * up_kernel     = nullptr;   // derived polyphase [7, 1, 2] F32
    struct ggml_tensor * down_filter   = nullptr;   // shared 12-tap [12, 1, 1] F32

    std::vector<float> latent_mean, latent_std;

    // Accelerator state for the whole chain (VAE decode, mel, BigVGAN, BWE).
    // Prepared lazily on the first graph and kept for the object's lifetime.
    struct ltx2_gpu_state gpu;
};

const struct ltx2_audio_config * ltx2_audio_config_of(const struct ltx2_audio_vae * a) {
    return a ? &a->cfg : nullptr;
}
int ltx2_audio_apply_final_activation(const struct ltx2_audio_vae * a, int bwe) {
    if (!a) { return -1; }
    return bwe ? a->bwe.apply_act_post : a->voc.apply_act_post;
}
int ltx2_audio_config_apply_final_activation(const struct ltx2_audio_vae * a, int bwe) {
    if (!a) { return -1; }
    return bwe ? a->bwe.config_apply_act_post : a->voc.config_apply_act_post;
}
int  ltx2_audio_n_tensors     (const struct ltx2_audio_vae * a) { return a ? a->n_tensors      : 0; }
int  ltx2_audio_n_tensors_used(const struct ltx2_audio_vae * a) { return a ? a->n_tensors_used : 0; }
void ltx2_audio_set_n_threads (struct ltx2_audio_vae * a, int n) { if (a && n > 0) { a->n_threads = n; } }
const float * ltx2_audio_latent_mean(const struct ltx2_audio_vae * a) { return a ? a->latent_mean.data() : nullptr; }
const float * ltx2_audio_latent_std (const struct ltx2_audio_vae * a) { return a ? a->latent_std.data()  : nullptr; }

bool ltx2_audio_set_latent_space(struct ltx2_audio_vae * a, int space) {
    if (!a || (space != LTX2_LATENT_NORMALIZED && space != LTX2_LATENT_DENORMALIZED)) { return false; }
    a->latent_space = space;
    return true;
}
int ltx2_audio_temporal_compression(const struct ltx2_audio_vae * a) {
    // One factor of 2 per resampling level, and there are vae_num_levels - 1 of
    // them (the last encoder level does not downsample, the first decoder level
    // does not upsample). ch_mult [1,2,4] -> 4.
    if (!a || a->cfg.vae_num_levels < 1) { return 0; }
    return 1 << (a->cfg.vae_num_levels - 1);
}

// The arithmetic lives in the _grid forms; these read the loaded config and
// delegate, so there is one copy and CI can sweep it without a checkpoint.
int64_t ltx2_audio_mel_frames_for_grid(int64_t n_latent_frames, int tc) {
    if (tc < 1 || n_latent_frames < 1) { return 0; }
    const int64_t n = (int64_t) tc * n_latent_frames - (tc - 1);
    return n < 1 ? 1 : n;
}

int64_t ltx2_audio_mel_frames_for(const struct ltx2_audio_vae * a, int64_t n_latent_frames) {
    return ltx2_audio_mel_frames_for_grid(n_latent_frames, ltx2_audio_temporal_compression(a));
}

// THE INVERSE OF ltx2_audio_mel_frames_for, AND IT MUST BE.
//
// This used to be `round(seconds * sample_rate/hop_length/tc)` -- a direct
// transcription of the reference (`audio_num_frames = round(duration_s *
// audio_latents_per_second)`, diffusers 0.40 `pipelines/ltx2/pipeline_ltx2.py`
// and its four siblings). That formula treats a latent as covering exactly
// tc mel frames. IT DOES NOT. The decoder's upsampling is causal: each of the
// (vae_num_levels - 1) levels interpolates 2x and then DROPS the first row
// along the time axis (`x = x[:, :, 1:, :]`, LTX2AudioUpsample.forward --
// verified by running it: 7 latents -> 13 -> 25, i.e. 4L-3), which is exactly
// what mel_frames_for(n) = tc*n - (tc-1) already says on the way out.
//
// So sizing with `round(sec * rate/hop/tc)` asks for a latent count whose
// DECODE is (tc-1) mel frames -- 0.030 s at hop 160 / 16 kHz -- shorter than
// the seconds requested, every time. On top of that sits the rounding of the
// latent count itself, worth up to half a latent step (0.020 s). The two are
// independent, and where they add in the same direction the pair crosses the
// one-video-frame A/V tolerance:
//
//   F = 1+8k frames at 24 fps, tc=4, 25 latents/s -> frac(25F/24) = (1+8k)/24
//     k%3==0 : rounds down 0.0017 s, total shortfall 0.0317 s   (in tolerance)
//     k%3==1 : rounds down 0.0150 s, total shortfall 0.0450 s   PAST 0.0417 s
//     k%3==2 : rounds UP   0.0117 s, total shortfall 0.0183 s   (in tolerance)
//
// That is the whole of the "one third of all valid frame counts cannot be
// muxed" defect. It is NOT a segmentation artefact and not a factor error; a
// single-pass 129-frame clip lands in exactly the same place.
//
// Inverting the emission instead -- mel frames wanted M = seconds*rate/hop, so
// n = round((M + tc - 1) / tc) -- removes the systematic term entirely and
// leaves only the rounding, bounded by half a latent step in MEL time
// (tc/2 * hop/rate = 0.020 s), comfortably inside 1/24 s. Swept over every
// 1+8k count to 2881: worst |video - audio| falls from 0.0450 s to 0.0183 s
// and the refusal count from 120 to 0.
//
// DELIBERATE DIVERGENCE FROM THE REFERENCE, and small: this asks for exactly
// one more audio latent than diffusers for k%3 in {0,1} and the same count for
// k%3==2 (0.04 s of extra tail). diffusers produces the same short audio we
// used to -- it simply never compares the two durations, so nothing there ever
// surfaced it. The A/V duration check in ltx2_txt2vid is kept as the net.
int64_t ltx2_audio_latent_frames_for_grid(double seconds, int sample_rate, int hop_length, int tc) {
    if (tc < 1 || hop_length < 1 || sample_rate < 1 || !(seconds > 0.0)) {
        return 0;
    }
    // Mel frames the requested span needs, then the latent count whose causal
    // decode emits them. Same `tc` the emission uses, so the two cannot drift.
    const double mel_frames = seconds * (double) sample_rate / (double) hop_length;
    const int64_t n = (int64_t) llround((mel_frames + (double) (tc - 1)) / (double) tc);
    return n < 1 ? 1 : n;
}

int64_t ltx2_audio_latent_frames_for(const struct ltx2_audio_vae * a, double seconds) {
    if (!a) { return 0; }
    return ltx2_audio_latent_frames_for_grid(seconds, a->cfg.sample_rate, a->cfg.hop_length,
                                             ltx2_audio_temporal_compression(a));
}

int ltx2_audio_latent_space_of(const struct ltx2_audio_vae * a) {
    return a ? a->latent_space : LTX2_LATENT_UNSET;
}

bool ltx2_audio_set_bandwidth_extension(struct ltx2_audio_vae * a, int on) {
    if (!a || (on != 0 && on != 1)) { return false; }
    a->bwe_on = on;
    return true;
}
int ltx2_audio_bandwidth_extension_of(const struct ltx2_audio_vae * a) {
    return a ? a->bwe_on : -1;
}

int ltx2_audio_missing_preconditions(const struct ltx2_audio_vae * a) {
    if (!a) { return LTX2_AUDIO_NEEDS_LATENT_SPACE | LTX2_AUDIO_NEEDS_BANDWIDTH; }
    int m = 0;
    if (a->latent_space == LTX2_LATENT_UNSET) { m |= LTX2_AUDIO_NEEDS_LATENT_SPACE; }
    if (a->bwe_on != 0 && a->bwe_on != 1)     { m |= LTX2_AUDIO_NEEDS_BANDWIDTH; }
    return m;
}

void ltx2_audio_free(struct ltx2_audio_vae * a) {
    if (!a) { return; }
    // The device buffers point into ctx_f32's tensors; free them first.
    ltx2_gpu_free(a->gpu);
    if (a->gguf)      { gguf_free(a->gguf); }
    if (a->ctx_f32)   { ggml_free(a->ctx_f32); }
    if (a->ctx_w)     { ggml_free(a->ctx_w); }
    if (a->ctx_extra) { ggml_free(a->ctx_extra); }
    delete a;
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

static bool aud_kv_u32(struct gguf_context * g, const char * key, int & out) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0) {
        fprintf(stderr, "ltx2_audio_load: missing KV `%s` -- this loader takes every geometric "
                        "constant from the file and will not invent defaults. Re-run "
                        "convert_ltx2_to_gguf.py.\n", key);
        return false;
    }
    // TYPE, not just presence. gguf_get_val_u32 GGML_ABORTs on a type mismatch,
    // which kills the process with a ggml-internal assert message instead of
    // naming the key -- the "raw parse error" failure mode. Check first so a
    // file that carries the key with the wrong type is a named refusal.
    if (gguf_get_kv_type(g, k) != GGUF_TYPE_UINT32) {
        fprintf(stderr, "ltx2_audio_load: KV `%s` is present but is type %s, not uint32 -- "
                        "the file was written by a converter this loader does not match. "
                        "Re-run convert_ltx2_to_gguf.py.\n",
                key, gguf_type_name(gguf_get_kv_type(g, k)));
        return false;
    }
    out = (int) gguf_get_val_u32(g, k);
    return true;
}

// THE FOUR KEYS THAT ONLY THE REGENERATED AUDIO GGUF CARRIES.
//
// Task 8b made `apply_final_activation` a live branch in the two BigVGAN
// generators, and made the converter record BOTH the checkpoint's config value
// and the value the weights force (they disagree for the BWE: the config says
// false, its act_post is trained). An audio GGUF written before that change
// carries neither key.
//
// Without this gate the failure still happened -- aud_load_generator would hit
// the missing key -- but only after the whole VAE decoder and the first
// generator's tensor claims, and the message read like any other missing
// constant. This says the one thing the operator needs: the FILE is stale.
// Checked up front, before any tensor work, so the diagnosis is the first
// thing printed rather than the last.
static bool aud_require_regenerated(struct gguf_context * g, const char * path) {
    static const char * const keys[4] = {
        "ltx2.audio.vocoder.apply_final_activation",
        "ltx2.audio.vocoder.config_apply_final_activation",
        "ltx2.audio.bwe.apply_final_activation",
        "ltx2.audio.bwe.config_apply_final_activation",
    };
    std::string missing;
    for (const char * k : keys) {
        if (gguf_find_key(g, k) < 0) { missing += (missing.empty() ? "" : ", "); missing += k; }
    }
    if (missing.empty()) { return true; }
    fprintf(stderr,
            "ltx2_audio_load: %s predates the Task 8b audio regeneration -- it is missing the "
            "required KV: %s\n"
            "ltx2_audio_load: `apply_final_activation` is a LIVE branch in both BigVGAN "
            "generators, and the BWE's checkpoint config disagrees with its trained weights, so "
            "neither value can be inferred from this file. Re-run convert_ltx2_to_gguf.py against "
            "ltx-2.5-audio-vae-bf16.safetensors and point LTX2_AUDIO_GGUF at the new file.\n",
            path, missing.c_str());
    return false;
}

static bool aud_kv_f32(struct gguf_context * g, const char * key, float & out) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0) {
        fprintf(stderr, "ltx2_audio_load: missing KV `%s`\n", key);
        return false;
    }
    out = gguf_get_val_f32(g, k);
    return true;
}

static bool aud_kv_i32arr(struct gguf_context * g, const char * key, std::vector<int> & out) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0 || gguf_get_arr_type(g, k) != GGUF_TYPE_INT32 || gguf_get_arr_n(g, k) == 0) {
        fprintf(stderr, "ltx2_audio_load: KV `%s` is missing, not int32, or empty\n", key);
        return false;
    }
    const int32_t * d = (const int32_t *) gguf_get_arr_data(g, k);
    out.assign(d, d + gguf_get_arr_n(g, k));
    return true;
}

static bool aud_read_f32(struct ggml_tensor * t, std::vector<float> & out) {
    const int64_t n = ggml_nelements(t);
    out.resize((size_t) n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), t->data, (size_t) n * sizeof(float));
    } else if (t->type == GGML_TYPE_BF16) {
        for (int64_t i = 0; i < n; i++) {
            uint32_t bits = (uint32_t) ((const uint16_t *) t->data)[i] << 16;
            float f; memcpy(&f, &bits, sizeof(f));
            out[(size_t) i] = f;
        }
    } else if (t->type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < n; i++) {
            out[(size_t) i] = ggml_fp16_to_fp32(((const ggml_fp16_t *) t->data)[i]);
        }
    } else {
        return false;
    }
    return true;
}

static bool aud_load_generator(aud_source & src, struct gguf_context * g,
                               const char * kv_tag, const char * prefix,
                               int mel_in, int out_ch, aud_gen_w & gen) {
    const std::string kt = std::string("ltx2.audio.") + kv_tag + ".";
    if (!aud_kv_i32arr(g, (kt + "upsample_rates").c_str(),     gen.rates) ||
        !aud_kv_i32arr(g, (kt + "upsample_kernels").c_str(),   gen.ukern) ||
        !aud_kv_i32arr(g, (kt + "resblock_kernels").c_str(),   gen.rkern) ||
        !aud_kv_i32arr(g, (kt + "resblock_dilations").c_str(), gen.rdil)  ||
        !aud_kv_u32   (g, (kt + "initial_channels").c_str(),   gen.initial_channels) ||
        !aud_kv_u32   (g, (kt + "use_tanh_at_final").c_str(),  gen.use_tanh) ||
        !aud_kv_u32   (g, (kt + "use_bias_at_final").c_str(),  gen.use_bias) ||
        !aud_kv_u32   (g, (kt + "apply_final_activation").c_str(), gen.apply_act_post) ||
        !aud_kv_u32   (g, (kt + "config_apply_final_activation").c_str(),
                       gen.config_apply_act_post)) {
        return false;
    }
    // The BWE config sets `apply_final_activation: false` while carrying a
    // TRAINED act_post (alpha RMS 0.58 against a zero initialisation). The
    // converter resolves that from the weight statistics and records both
    // values; this loader reports the override rather than hiding it, and
    // `apply_act_post` is a live branch in aud_generator -- not a constant the
    // graph ignores.
    if (gen.apply_act_post != gen.config_apply_act_post) {
        fprintf(stderr, "ltx2_audio_load: %s runs its final activation even though the "
                        "checkpoint config says apply_final_activation=%d -- act_post was "
                        "trained, so skipping it would discard a trained layer. See "
                        "AUDIO_ACT_POST_TRAINED_RMS in convert_ltx2_to_gguf.py.\n",
                prefix, gen.config_apply_act_post);
    }
    const size_t n_up = gen.rates.size();
    const size_t n_k  = gen.rkern.size();
    if (gen.ukern.size() != n_up || n_k == 0 || gen.rdil.size() % n_k != 0) {
        src.fail(std::string(prefix) + ": the upsample/resblock KV arrays are inconsistent");
        return false;
    }
    const size_t n_dil = gen.rdil.size() / n_k;

    const std::string p = prefix;
    int ch = gen.initial_channels;
    if (!src.conv1d(gen.conv_pre, p + ".conv_pre", mel_in, ch, 7)) { return false; }
    for (size_t i = 0; i < n_up; i++) {
        aud_conv_w u;
        if (!src.convT1d(u, p + ".ups." + std::to_string(i), ch, ch / 2, gen.ukern[i])) { return false; }
        gen.ups.push_back(u);
        ch /= 2;

        for (size_t j = 0; j < n_k; j++) {
            aud_amp_w amp;
            amp.kernel = gen.rkern[j];
            const size_t r = i * n_k + j;
            const std::string rp = p + ".resblocks." + std::to_string(r);
            for (size_t l = 0; l < n_dil; l++) {
                const int d = gen.rdil[j * n_dil + l];
                amp.dil.push_back(d);
                aud_conv_w c1, c2;
                if (!src.conv1d(c1, rp + ".convs1." + std::to_string(l), ch, ch, amp.kernel)) { return false; }
                if (!src.conv1d(c2, rp + ".convs2." + std::to_string(l), ch, ch, amp.kernel)) { return false; }
                amp.c1.push_back(c1);
                amp.c2.push_back(c2);
                for (int which = 0; which < 2; which++) {
                    const std::string ap = rp + (which ? ".acts2." : ".acts1.") + std::to_string(l);
                    aud_act_w act;
                    act.alpha = src.claim(ap + ".act.alpha");
                    act.beta  = src.claim(ap + ".act.beta");
                    act.filt  = src.claim(ap + ".downsample.lowpass.filter");
                    struct ggml_tensor * uf = src.claim(ap + ".upsample.filter");
                    if (!act.alpha || !act.beta || !act.filt || !uf) { return false; }
                    if (!src.shape(act.alpha, ap + ".act.alpha", { ch }) ||
                        !src.shape(act.beta,  ap + ".act.beta",  { ch }) ||
                        !src.shape(act.filt,  ap + ".downsample.lowpass.filter",
                                   { LTX2_AUDIO_RESAMPLE_K, 1, 1 }) ||
                        !src.shape(uf, ap + ".upsample.filter", { LTX2_AUDIO_RESAMPLE_K, 1, 1 })) {
                        return false;
                    }
                    (which ? amp.a2 : amp.a1).push_back(act);
                }
            }
            gen.rb.push_back(amp);
        }
    }
    {
        const std::string ap = p + ".act_post";
        gen.act_post.alpha = src.claim(ap + ".act.alpha");
        gen.act_post.beta  = src.claim(ap + ".act.beta");
        gen.act_post.filt  = src.claim(ap + ".downsample.lowpass.filter");
        struct ggml_tensor * uf = src.claim(ap + ".upsample.filter");
        if (!gen.act_post.alpha || !gen.act_post.beta || !gen.act_post.filt || !uf) { return false; }
        if (!src.shape(gen.act_post.alpha, ap + ".act.alpha", { ch }) ||
            !src.shape(gen.act_post.beta,  ap + ".act.beta",  { ch })) { return false; }
    }
    if (!src.conv1d(gen.conv_post, p + ".conv_post", ch, out_ch, 7, gen.use_bias != 0)) { return false; }
    // A resblock the KV does not describe must not be silently ignored.
    if (src.find(p + ".resblocks." + std::to_string(n_up * n_k) + ".convs1.0.weight")) {
        src.fail(std::string(prefix) + " has more resblocks than upsample_rates x "
                 "resblock_kernels describes");
        return false;
    }
    return true;
}

struct ltx2_audio_vae * ltx2_audio_load(const char * path) {
    if (!path || !path[0]) {
        fprintf(stderr, "ltx2_audio_load: no path\n");
        return nullptr;
    }
    struct ltx2_audio_vae * a = new ltx2_audio_vae();
    struct gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &a->ctx_w };
    a->gguf = gguf_init_from_file(path, gp);
    if (!a->gguf) {
        fprintf(stderr, "ltx2_audio_load: cannot open %s\n", path);
        ltx2_audio_free(a);
        return nullptr;
    }

    {
        const int64_t k = gguf_find_key(a->gguf, "ltx2.vae_kind");
        const char * kind = k < 0 ? "" : gguf_get_val_str(a->gguf, k);
        if (strcmp(kind, "audio") != 0) {
            fprintf(stderr, "ltx2_audio_load: %s has ltx2.vae_kind=\"%s\", expected \"audio\". "
                            "The video VAEs decode a 3-D latent to RGB and share none of this "
                            "file's vocoder; loading one here would claim nothing and report an "
                            "empty model.\n", path, kind);
            ltx2_audio_free(a);
            return nullptr;
        }
    }

    if (!aud_require_regenerated(a->gguf, path)) { ltx2_audio_free(a); return nullptr; }

    struct ltx2_audio_config & c = a->cfg;
    bool ok = true;
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.sample_rate",         c.sample_rate);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.output_sample_rate",  c.output_sample_rate);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.channels",            c.channels);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.latent_channels",     c.latent_channels);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.z_channels",          c.z_channels);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.mel_bins",            c.mel_bins);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.mel_latent_bins",     c.mel_latent_bins);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.vae_num_res_blocks",  c.vae_num_res_blocks);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.vae_num_levels",      c.vae_num_levels);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.hop_length",          c.hop_length);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.bwe.hop_length",      c.bwe_hop_length);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.bwe.n_fft",           c.bwe_n_fft);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.bwe.upsample_total",  c.bwe_upsample_total);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.bwe.is_residual",     c.bwe_is_residual);
    ok = ok && aud_kv_u32(a->gguf, "ltx2.audio.snake_logscale",      c.snake_logscale);
    ok = ok && aud_kv_f32(a->gguf, "ltx2.audio.norm_eps",            c.norm_eps);
    ok = ok && aud_kv_f32(a->gguf, "ltx2.audio.mel_clip",            c.mel_clip);
    if (!ok) { ltx2_audio_free(a); return nullptr; }

    aud_source src;
    a->n_tensors = (int) gguf_get_n_tensors(a->gguf);
    int n_skipped = 0;
    for (int i = 0; i < a->n_tensors; i++) {
        const char * n = gguf_get_tensor_name(a->gguf, i);
        src.byname[n] = ggml_get_tensor(a->ctx_w, n);
        // The encoder is not part of a decode path, and inverse_basis is the
        // iSTFT the decode never runs. Both are counted, not claimed.
        if (strncmp(n, "audio_vae.encoder.", 18) == 0 ||
            strcmp(n, "vocoder.mel_stft.stft_fn.inverse_basis") == 0) {
            n_skipped++;
        }
    }

    auto bail = [&](const std::string & why) {
        fprintf(stderr, "ltx2_audio_load: %s (%s)\n", why.c_str(), path);
        ltx2_audio_free(a);
        return (struct ltx2_audio_vae *) nullptr;
    };

    // ---- audio VAE decoder -------------------------------------------------
    // ch_mult is [1, 2, 4] here; the decoder walks levels HIGH to LOW, so the
    // channel chain is read off conv_in and then confirmed at every block.
    int ch = 0;
    {
        struct ggml_tensor * w = src.find("audio_vae.decoder.conv_in.conv.weight");
        if (!w) { return bail("missing tensor \"audio_vae.decoder.conv_in.conv.weight\""); }
        ch = (int) w->ne[3];
        if (!src.conv2d(a->vae_conv_in, "audio_vae.decoder.conv_in", c.z_channels, ch, 3)) {
            return bail(src.first_error);
        }
    }
    for (int m = 1; m <= 2; m++) {
        aud_res_w & r = (m == 1 ? a->vae_mid1 : a->vae_mid2);
        const std::string p = "audio_vae.decoder.mid.block_" + std::to_string(m);
        if (!src.conv2d(r.c1, p + ".conv1", ch, ch, 3) ||
            !src.conv2d(r.c2, p + ".conv2", ch, ch, 3)) { return bail(src.first_error); }
        if (src.find(p + ".nin_shortcut.conv.weight")) {
            return bail(p + " carries a nin_shortcut, but its channel count does not change");
        }
    }
    for (int lev = c.vae_num_levels - 1; lev >= 0; lev--) {
        std::vector<aud_res_w> blocks;
        for (int b = 0; b <= c.vae_num_res_blocks; b++) {
            const std::string p = "audio_vae.decoder.up." + std::to_string(lev) +
                                  ".block." + std::to_string(b);
            struct ggml_tensor * w1 = src.find(p + ".conv1.conv.weight");
            if (!w1) { return bail("missing tensor \"" + p + ".conv1.conv.weight\""); }
            const int oc = (int) w1->ne[3];
            aud_res_w r;
            if (!src.conv2d(r.c1, p + ".conv1", ch, oc, 3) ||
                !src.conv2d(r.c2, p + ".conv2", oc, oc, 3)) { return bail(src.first_error); }
            r.has_nin = (oc != ch);
            if (r.has_nin != (src.find(p + ".nin_shortcut.conv.weight") != nullptr)) {
                return bail(p + ": a shortcut conv is present exactly when in != out, and this "
                                "block disagrees");
            }
            if (r.has_nin && !src.conv2d(r.nin, p + ".nin_shortcut", ch, oc, 1)) {
                return bail(src.first_error);
            }
            ch = oc;
            blocks.push_back(r);
        }
        a->vae_up.push_back(blocks);
        aud_conv_w up;
        const std::string up_p = "audio_vae.decoder.up." + std::to_string(lev) + ".upsample.conv";
        const bool want_up = (lev != 0);
        if (want_up != (src.find(up_p + ".conv.weight") != nullptr)) {
            return bail("decoder up level " + std::to_string(lev) + ": the presence of an upsample "
                        "conv disagrees with `upsample at every level but 0`");
        }
        if (want_up && !src.conv2d(up, up_p, ch, ch, 3)) { return bail(src.first_error); }
        a->vae_up_conv.push_back(up);
    }
    if (src.find("audio_vae.decoder.up." + std::to_string(c.vae_num_levels) + ".block.0.conv1.conv.weight")) {
        return bail("the decoder has more up levels than `ltx2.audio.vae_num_levels` describes");
    }
    if (!src.conv2d(a->vae_conv_out, "audio_vae.decoder.conv_out", ch, c.channels, 3)) {
        return bail(src.first_error);
    }

    // ---- the two generators ------------------------------------------------
    if (!aud_load_generator(src, a->gguf, "vocoder", "vocoder.vocoder",
                            c.channels * c.mel_bins, c.channels, a->voc)) {
        return bail(src.first_error.empty() ? "the main vocoder failed to load" : src.first_error);
    }
    if (!aud_load_generator(src, a->gguf, "bwe", "vocoder.bwe_generator",
                            c.channels * c.mel_bins, c.channels, a->bwe)) {
        return bail(src.first_error.empty() ? "the BWE generator failed to load" : src.first_error);
    }

    // ---- mel + STFT bases --------------------------------------------------
    {
        const int n_freq = c.bwe_n_fft / 2 + 1;
        a->mel_basis  = src.claim("vocoder.mel_stft.mel_basis");
        a->stft_basis = src.claim("vocoder.mel_stft.stft_fn.forward_basis");
        if (!a->mel_basis || !a->stft_basis) { return bail(src.first_error); }
        if (!src.shape(a->mel_basis,  "vocoder.mel_stft.mel_basis", { n_freq, c.mel_bins }) ||
            !src.shape(a->stft_basis, "vocoder.mel_stft.stft_fn.forward_basis",
                       { c.bwe_n_fft, 1, 2 * n_freq })) {
            return bail(src.first_error);
        }
    }

    // ---- the resample filters are ONE filter -------------------------------
    // The polyphase up-kernel is derived once and shared. That is only sound
    // if every stored filter is the same, so it is checked rather than
    // assumed: 400 filters, bit-identical, and a checkpoint where they are not
    // fails here instead of decoding with the wrong one 399 times.
    {
        std::vector<float> ref, cur;
        std::string ref_name;
        int n_filters = 0;
        for (int i = 0; i < a->n_tensors; i++) {
            const char * n = gguf_get_tensor_name(a->gguf, i);
            const size_t len = strlen(n);
            if (len < 7 || strcmp(n + len - 7, ".filter") != 0) { continue; }
            n_filters++;
            struct ggml_tensor * t = src.byname[n];
            src.used.insert(n);
            if (!aud_read_f32(t, cur)) { return bail(std::string("filter \"") + n + "\" has an unsupported type"); }
            if (ref.empty()) { ref = cur; ref_name = n; continue; }
            if (cur.size() != ref.size() || memcmp(cur.data(), ref.data(), cur.size() * sizeof(float)) != 0) {
                return bail(std::string("resample filter \"") + n + "\" differs from \"" + ref_name +
                            "\"; this decoder derives ONE shared polyphase kernel and would use the "
                            "wrong one everywhere else");
            }
        }
        if (n_filters == 0 || (int) ref.size() != LTX2_AUDIO_RESAMPLE_K) {
            return bail("the anti-alias filters are missing or not " +
                        std::to_string(LTX2_AUDIO_RESAMPLE_K) + " taps");
        }
        // Store the verified filter taps temporarily until ctx_f32 is built below.
        // Pre-widening all decode weights + derived kernels into ctx_f32 eliminates
        // ~1,100 in-graph BF16->F32 CPY nodes, avoids per-run host staging, and
        // enables Vulkan fused SnakeBeta + pre-transposed GEMM+col2im_1d upsampling.
        size_t f32_bytes = 0;
        auto add_sz = [&](int64_t nelems) {
            f32_bytes += ggml_tensor_overhead() +
                         GGML_PAD((size_t) nelems * sizeof(float), GGML_MEM_ALIGN) + 64;
        };
        auto add_t = [&](struct ggml_tensor * t) { if (t) { add_sz(ggml_nelements(t)); } };
        auto add_conv = [&](const aud_conv_w & cw) { add_t(cw.w); add_t(cw.b); };
        auto add_res  = [&](const aud_res_w & rw) {
            add_conv(rw.c1); add_conv(rw.c2); if (rw.has_nin) { add_conv(rw.nin); }
        };
        auto add_act = [&](const aud_act_w & aw) {
            add_t(aw.alpha); add_t(aw.beta);
        };
        auto add_gen = [&](const aud_gen_w & gw) {
            add_conv(gw.conv_pre);
            for (const auto & u : gw.ups) { add_conv(u); }
            for (const auto & r : gw.rb) {
                for (const auto & c1 : r.c1) { add_conv(c1); }
                for (const auto & c2 : r.c2) { add_conv(c2); }
                for (const auto & a1 : r.a1) { add_act(a1); }
                for (const auto & a2 : r.a2) { add_act(a2); }
            }
            add_act(gw.act_post);
            add_conv(gw.conv_post);
        };
        add_conv(a->vae_conv_in);
        add_res(a->vae_mid1);
        add_res(a->vae_mid2);
        for (const auto & lvl : a->vae_up) { for (const auto & r : lvl) { add_res(r); } }
        for (const auto & u : a->vae_up_conv) { add_conv(u); }
        add_conv(a->vae_conv_out);
        add_gen(a->voc);
        add_gen(a->bwe);
        add_t(a->mel_basis);
        add_t(a->stft_basis);
        add_sz((LTX2_AUDIO_RESAMPLE_K / 2 + 1) * 2); // up_kernel [7, 1, 2]
        add_sz(LTX2_AUDIO_RESAMPLE_K);               // down_filter [12, 1, 1]

        struct ggml_init_params ip = { f32_bytes + 1024 * 1024, nullptr, /*.no_alloc =*/ false };
        a->ctx_f32 = ggml_init(ip);
        if (!a->ctx_f32) { return bail("could not allocate the F32 decode weight context"); }

        auto widen_t = [&](struct ggml_tensor * & t) -> bool {
            if (!t) { return true; }
            std::vector<float> tmp;
            if (!aud_read_f32(t, tmp)) { return false; }
            struct ggml_tensor * dst = ggml_new_tensor(a->ctx_f32, GGML_TYPE_F32, ggml_n_dims(t), t->ne);
            if (!dst) { return false; }
            ggml_set_name(dst, ggml_get_name(t));
            memcpy(dst->data, tmp.data(), tmp.size() * sizeof(float));
            t = dst;
            return true;
        };
        auto widen_conv = [&](aud_conv_w & cw) -> bool {
            return widen_t(cw.w) && widen_t(cw.b);
        };
        auto widen_convT = [&](aud_conv_w & cw) -> bool {
            if (!cw.w) { return false; }
            const int64_t K    = cw.w->ne[0];
            const int64_t Cout = cw.w->ne[1];
            const int64_t Cin  = cw.w->ne[2];
            std::vector<float> tmp;
            if (!aud_read_f32(cw.w, tmp)) { return false; }
            struct ggml_tensor * wt = ggml_new_tensor_2d(a->ctx_f32, GGML_TYPE_F32, Cin, K * Cout);
            if (!wt) { return false; }
            ggml_set_name(wt, ggml_get_name(cw.w));
            float * d = (float *) wt->data;
            for (int64_t ic = 0; ic < Cin; ic++) {
                for (int64_t oc = 0; oc < Cout; oc++) {
                    for (int64_t k = 0; k < K; k++) {
                        d[(size_t) ((oc * K + k) * Cin + ic)] =
                            tmp[(size_t) ((ic * Cout + oc) * K + k)];
                    }
                }
            }
            cw.w_t  = wt;
            cw.k    = K;
            cw.cout = Cout;
            return widen_t(cw.b);
        };
        auto widen_res = [&](aud_res_w & rw) -> bool {
            return widen_conv(rw.c1) && widen_conv(rw.c2) && (!rw.has_nin || widen_conv(rw.nin));
        };

        a->up_kernel = ltx2_audio_build_up_kernel(a->ctx_f32, ref.data(), (int) ref.size());
        if (!a->up_kernel) { return bail("could not build the polyphase up-sampling kernel"); }
        a->down_filter = ggml_new_tensor_3d(a->ctx_f32, GGML_TYPE_F32, LTX2_AUDIO_RESAMPLE_K, 1, 1);
        if (!a->down_filter) { return bail("could not build the shared lowpass filter tensor"); }
        memcpy(a->down_filter->data, ref.data(), ref.size() * sizeof(float));

        const int logscale = c.snake_logscale;
        auto widen_act = [&](aud_act_w & aw) -> bool {
            std::vector<float> al, be;
            if (!aud_read_f32(aw.alpha, al) || !aud_read_f32(aw.beta, be)) { return false; }
            const int64_t C = (int64_t) al.size();
            struct ggml_tensor * ta = ggml_new_tensor_2d(a->ctx_f32, GGML_TYPE_F32, 1, C);
            struct ggml_tensor * tb = ggml_new_tensor_2d(a->ctx_f32, GGML_TYPE_F32, 1, C);
            if (!ta || !tb) { return false; }
            float * da = (float *) ta->data;
            float * db = (float *) tb->data;
            for (int64_t ci = 0; ci < C; ci++) {
                const double av = logscale ? exp((double) al[(size_t) ci]) : (double) al[(size_t) ci];
                const double bv = logscale ? exp((double) be[(size_t) ci]) : (double) be[(size_t) ci];
                da[ci] = (float) av;
                db[ci] = (float) (1.0 / (bv + 1e-9));
            }
            aw.a_eff     = ta;
            aw.inv_b_eff = tb;
            aw.filt      = a->down_filter;
            return true;
        };
        auto widen_gen = [&](aud_gen_w & gw) -> bool {
            if (!widen_conv(gw.conv_pre)) { return false; }
            for (auto & u : gw.ups) { if (!widen_convT(u)) { return false; } }
            for (auto & r : gw.rb) {
                for (auto & c1 : r.c1) { if (!widen_conv(c1)) { return false; } }
                for (auto & c2 : r.c2) { if (!widen_conv(c2)) { return false; } }
                for (auto & a1 : r.a1) { if (!widen_act(a1))  { return false; } }
                for (auto & a2 : r.a2) { if (!widen_act(a2))  { return false; } }
            }
            return widen_act(gw.act_post) && widen_conv(gw.conv_post);
        };

        bool wok = widen_conv(a->vae_conv_in) && widen_res(a->vae_mid1) && widen_res(a->vae_mid2);
        for (auto & lvl : a->vae_up) { for (auto & r : lvl) { wok = wok && widen_res(r); } }
        for (auto & u : a->vae_up_conv) { wok = wok && widen_conv(u); }
        wok = wok && widen_conv(a->vae_conv_out) &&
              widen_gen(a->voc) && widen_gen(a->bwe) &&
              widen_t(a->mel_basis) && widen_t(a->stft_basis);
        if (!wok) { return bail("failed to widen audio decode weights to F32"); }
    }

    // ---- per-channel statistics -------------------------------------------
    for (const char * nm : { "audio_vae.per_channel_statistics.mean-of-means",
                             "audio_vae.per_channel_statistics.std-of-means" }) {
        struct ggml_tensor * t = src.claim(nm);
        if (!t) { return bail(src.first_error); }
        if (ggml_nelements(t) != c.latent_channels) {
            return bail(std::string("tensor \"") + nm + "\" is not [latent_channels]");
        }
        std::vector<float> & dst = strstr(nm, "mean-of-means") ? a->latent_mean : a->latent_std;
        if (!aud_read_f32(t, dst)) {
            return bail(std::string("tensor \"") + nm + "\" has an unsupported type");
        }
    }

    a->n_tensors_used = (int) src.used.size();
    if (a->n_tensors_used + n_skipped != a->n_tensors) {
        for (int i = 0; i < a->n_tensors; i++) {
            const char * n = gguf_get_tensor_name(a->gguf, i);
            if (strncmp(n, "audio_vae.encoder.", 18) == 0) { continue; }
            if (strcmp(n, "vocoder.mel_stft.stft_fn.inverse_basis") == 0) { continue; }
            if (src.used.count(n) == 0) {
                return bail(std::string("tensor \"") + n + "\" is in the file but was not claimed "
                            "by this loader");
            }
        }
    }
    return a;
}

// ---------------------------------------------------------------------------
// Compute helper: build one graph, run it on the CPU, read the output back.
// ---------------------------------------------------------------------------

namespace {

// THE AUDIO CHAIN STAYS ON THE CPU WHEN THE DEVICE IS CUDA-LIKE, and this is
// the reason. THE PIN ITSELF NOW LIVES IN ltx2_stage_forced_to_cpu
// (llama-ltx2-gpu.cpp) -- only the shape analysis stays here, next to the
// aud_upsample_2x that produces the offending grid.
//
// It moved because a predicate that lived here was invisible to
// ltx2_audio_would_use_gpu, which asks ltx2_stage_forced_to_cpu. On a CUDA host
// that predicate answered "the chain is accelerated" while this one had already
// routed it to the CPU, so test_audio_decode_backend_parity compared the CPU
// against itself and passed green having measured nothing. One pin, one place,
// one answer.
//
// ggml-cuda's CONCAT launches `dim3 grid(dst->ne[1], dst->ne[2], dst->ne[3])`
// (ggml/src/ggml-cuda/concat.cu:192, and the contiguous path at :84 is the same
// shape). CUDA caps grid.y and grid.z at 65535. aud_upsample_2x duplicates the
// time axis with
//
//     s = ggml_concat(ctx, s, s, 1);      // dst [2W, 2, H*C, 1]
//
// so grid.z is H*C -- mel frames times channels. That is fine for a short clip
// and is NOT fine for a long one:
//
//   25 frames @ 24 fps  ->  H*C ~ 2.6e4   renders, audio in the container
//   1441 frames @ 24 fps -> H*C ~ 3.8e5   cudaErrorInvalidValue
//
// which is exactly what killed the first two 60-second renders on the Blackwell
// box, both times immediately after the video decode finished:
//
//   ggml_cuda_compute_forward: CONCAT failed
//   CUDA error: invalid argument
//   ggml-cuda.cu:105: CUDA error
//
// A CUDA error is a GGML_ABORT, so ltx2_gpu_run's per-graph CPU fallback never
// runs -- the process dies. There is no way to try-and-recover, so the decision
// has to be made before the launch.
//
// Not silently: the log line says which stage went where. The audio weights are
// 0.34 GiB against the encoder's 26, so this costs essentially none of the
// host-RAM relief this work is for. Vulkan is unaffected and keeps the device.
// LLAMA_LTX2_AUDIO_CUDA=1 forces it back on for anyone fixing the kernel.
//
// The real fix belongs in ggml-cuda's CONCAT (fold the overflowing axis into
// grid.x, which is 2^31-1) and is not attempted here.
//
// The predicate that acts on all of the above is ltx2_stage_forced_to_cpu's
// "audio" branch, reached from ltx2_gpu_prepare below. Nothing in this file
// needs to test the device any more.

struct aud_run {
    struct ggml_context * ctx  = nullptr;
    struct ggml_cgraph  * gf   = nullptr;
    size_t n_nodes = 0;

    bool begin(size_t nodes) {
        n_nodes = nodes;
        const size_t mem = nodes * (ggml_tensor_overhead() + 128) +
                           ggml_graph_overhead_custom(nodes, false);
        struct ggml_init_params gp = { mem, nullptr, /*.no_alloc =*/ true };
        ctx = ggml_init(gp);
        return ctx != nullptr;
    }
    // `inputs` are (tensor, host data) pairs set after allocation.
    //
    // Tries the device first (ggml_backend_sched over {GPU, CPU}, so an op
    // ggml-cuda or ggml-vulkan does not implement falls back per-op instead of
    // failing the chain) and retries wholly on the CPU if that does not come
    // back clean. `a` carries both the weight context and the cached
    // accelerator state, so the VAE/BigVGAN weights upload once for the whole
    // audio chain rather than once per graph.
    bool compute(struct ggml_tensor * out, struct ltx2_audio_vae * a,
                 const std::vector<std::pair<struct ggml_tensor *, const float *>> & inputs,
                 std::vector<float> & result) {
        gf = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(gf, out);

        if (a && ltx2_gpu_prepare(a->gpu, a->ctx_f32 ? a->ctx_f32 : a->ctx_w, a->n_threads, "audio", "audio chain")) {
            std::vector<std::pair<struct ggml_tensor *, const void *>> ins;
            ins.reserve(inputs.size());
            for (const auto & in : inputs) { ins.push_back({ in.first, (const void *) in.second }); }
            result.resize((size_t) ggml_nelements(out));
            if (ltx2_gpu_run(a->gpu, gf, ins, { { out, (void *) result.data() } }, "audio")) {
                return true;
            }
            // NO CPU RETRY HERE, and that is deliberate. The chain's weights are
            // device-resident by now, so their ->data is device memory; handing
            // this same graph to the CPU backend makes it read a Vulkan/CUDA
            // allocation as host memory and segfault inside
            // ggml_compute_forward_dup. That is verified rather than argued --
            // test_gpu_degradation_paths forces a run failure, and the retry
            // this code used to do crashed every time.
            //
            // The degradation that DOES work is upstream: no device, backend
            // init failure, or a weight upload that failed and rolled every
            // tensor back to host memory all make ltx2_gpu_prepare return false,
            // and the CPU block below is then the pre-offload code over
            // host-resident weights. That path is what the test exercises
            // end-to-end.
            result.clear();
            fprintf(stderr, "ltx2_audio: an accelerated graph failed and the chain's weights are "
                            "device-resident, so there is no CPU graph to retry -- set "
                            "LLAMA_LTX2_DEVICE=CPU or LLAMA_LTX2_CPU_STAGES=audio\n");
            return false;
        }

        ggml_backend_t backend = ggml_backend_cpu_init();
        if (!backend) { return false; }
        ggml_backend_cpu_set_n_threads(backend, a ? a->n_threads : 4);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        bool good = alloc && ggml_gallocr_alloc_graph(alloc, gf);
        if (good) {
            for (const auto & in : inputs) {
                ggml_backend_tensor_set(in.first, in.second, 0, ggml_nbytes(in.first));
            }
            good = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        }
        if (good) {
            result.resize((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        }
        if (alloc) { ggml_gallocr_free(alloc); }
        ggml_backend_free(backend);
        return good;
    }
    ~aud_run() { if (ctx) { ggml_free(ctx); } }
};

}  // namespace

// ---------------------------------------------------------------------------
// Stage 1: latent -> stereo log-mel
// ---------------------------------------------------------------------------

static struct ggml_tensor * aud_vae_resblock(
    struct ggml_context * ctx, struct ltx2_audio_vae * a, struct ggml_tensor * x,
    const aud_res_w & r
) {
    const float eps = a->cfg.norm_eps;
    struct ggml_tensor * h = ggml_silu(ctx, aud_pixel_norm(ctx, x, eps));
    h = aud_conv2d_causal(ctx, h, r.c1.w, r.c1.b, 1);
    if (!h) { return nullptr; }
    h = ggml_silu(ctx, aud_pixel_norm(ctx, h, eps));
    h = aud_conv2d_causal(ctx, h, r.c2.w, r.c2.b, 1);
    if (!h) { return nullptr; }
    if (r.has_nin) {
        x = aud_conv2d_causal(ctx, x, r.nin.w, r.nin.b, 1);
        if (!x) { return nullptr; }
    }
    return ggml_add(ctx, x, h);
}

bool ltx2_audio_decode_mel(struct ltx2_audio_vae * a, struct ggml_tensor * latent,
                           float ** mel, int * n_frames) {
    if (!a || !latent || !mel || !n_frames) {
        fprintf(stderr, "ltx2_audio_decode_mel: vae, latent, mel and n_frames are all required\n");
        return false;
    }
    *mel = nullptr;
    *n_frames = 0;
    const struct ltx2_audio_config & c = a->cfg;

    if (latent->type != GGML_TYPE_F32 || !ggml_is_contiguous(latent)) {
        fprintf(stderr, "ltx2_audio_decode_mel: the latent must be contiguous F32\n");
        return false;
    }
    if (latent->ne[0] != c.latent_channels || latent->ne[2] != 1 || latent->ne[3] != 1) {
        fprintf(stderr, "ltx2_audio_decode_mel: the latent must be [latent_channels=%d, frames], "
                        "got ne = [%lld,%lld,%lld,%lld]\n", c.latent_channels,
                (long long) latent->ne[0], (long long) latent->ne[1],
                (long long) latent->ne[2], (long long) latent->ne[3]);
        return false;
    }
    const int64_t T = latent->ne[1];
    if (T < 1) {
        fprintf(stderr, "ltx2_audio_decode_mel: the latent has no frames\n");
        return false;
    }

    if (a->latent_space == LTX2_LATENT_UNSET) {
        fprintf(stderr, "ltx2_audio_decode_mel: the latent space was never declared. Call "
                        "ltx2_audio_set_latent_space with LTX2_LATENT_NORMALIZED or "
                        "LTX2_LATENT_DENORMALIZED. There is no default: a still-normalised latent "
                        "decodes to a mel that is a plausible spectrogram and vocodes to audio "
                        "that passes every RMS and finiteness check.\n");
        return false;
    }

    // Un-normalise if asked, and cross-check the magnitude either way. A
    // decoder-space latent has RMS ~= sqrt(mean(mean_c^2 + std_c^2)), which is
    // 1.54 for this checkpoint; a normalised one is ~1.0. Those are close
    // enough that a hard refusal would misfire, so the gate is a factor of 3
    // BELOW the decoder-space value -- it catches "the un-normalisation was
    // skipped entirely on a near-zero-mean latent", not a loud generation.
    std::vector<float> z((size_t) ggml_nelements(latent));
    memcpy(z.data(), latent->data, ggml_nbytes(latent));
    if (a->latent_space == LTX2_LATENT_NORMALIZED) {
        for (size_t i = 0; i < z.size(); i++) {
            const int ci = (int) (i % (size_t) c.latent_channels);
            z[i] = z[i] * a->latent_std[ci] + a->latent_mean[ci];
        }
    }

    // [latent_channels, T] with index c_z*mel_latent + m  ->  [W=mel_latent,
    // H=T, C=z_channels]. NOT a reshape: the two orders differ.
    const int ML = c.mel_latent_bins, ZC = c.z_channels;
    std::vector<float> zin((size_t) ML * (size_t) T * (size_t) ZC);
    for (int64_t t = 0; t < T; t++) {
        for (int zc = 0; zc < ZC; zc++) {
            for (int m = 0; m < ML; m++) {
                zin[(size_t) ((zc * T + t) * ML + m)] =
                    z[(size_t) (t * c.latent_channels + zc * ML + m)];
            }
        }
    }

    aud_run run;
    if (!run.begin(4096)) {
        fprintf(stderr, "ltx2_audio_decode_mel: could not allocate the graph context\n");
        return false;
    }
    struct ggml_context * ctx = run.ctx;
    struct ggml_tensor * inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ML, T, ZC, 1);
    ggml_set_input(inp);

    struct ggml_tensor * x = aud_conv2d_causal(ctx, inp, a->vae_conv_in.w, a->vae_conv_in.b, 1);
    if (x) { x = aud_vae_resblock(ctx, a, x, a->vae_mid1); }
    if (x) { x = aud_vae_resblock(ctx, a, x, a->vae_mid2); }
    for (size_t i = 0; x && i < a->vae_up.size(); i++) {
        for (const aud_res_w & r : a->vae_up[i]) {
            x = aud_vae_resblock(ctx, a, x, r);
            if (!x) { break; }
        }
        if (!x) { break; }
        if (a->vae_up_conv[i].w) {
            x = aud_upsample_2x(ctx, x);
            x = aud_conv2d_causal(ctx, x, a->vae_up_conv[i].w, a->vae_up_conv[i].b, 1);
            x = aud_drop_first_row(ctx, x);
        }
    }
    if (x) {
        x = ggml_silu(ctx, aud_pixel_norm(ctx, x, c.norm_eps));
        x = aud_conv2d_causal(ctx, x, a->vae_conv_out.w, a->vae_conv_out.b, 1);
    }
    if (!x) {
        fprintf(stderr, "ltx2_audio_decode_mel: the decoder graph failed to build\n");
        return false;
    }
    ggml_set_output(x);

    std::vector<float> out;
    if (!run.compute(x, a, { { inp, zin.data() } }, out)) {
        fprintf(stderr, "ltx2_audio_decode_mel: the decoder graph failed to run\n");
        return false;
    }
    // The decoder resamples time by ltx2_audio_temporal_compression(), losing
    // the (Tc - 1) frames the causal trim drops: T -> Tc*T - (Tc - 1).
    const int64_t TO = ltx2_audio_mel_frames_for(a, T);
    if (x->ne[0] != c.mel_bins || x->ne[1] != TO || x->ne[2] != c.channels) {
        fprintf(stderr, "ltx2_audio_decode_mel: the decoder emitted [%lld,%lld,%lld], expected "
                        "[%d,%lld,%d]\n", (long long) x->ne[0], (long long) x->ne[1],
                (long long) x->ne[2], c.mel_bins, (long long) TO, c.channels);
        return false;
    }

    // [mel, TO, C] -> the vocoder's [C*mel_bins, TO] with channel index c*64+m.
    const int MB = c.mel_bins, CH = c.channels;
    float * m = (float *) malloc((size_t) MB * CH * (size_t) TO * sizeof(float));
    if (!m) { return false; }
    for (int64_t t = 0; t < TO; t++) {
        for (int ci = 0; ci < CH; ci++) {
            for (int b = 0; b < MB; b++) {
                m[(size_t) (t * (int64_t) (MB * CH) + ci * MB + b)] =
                    out[(size_t) ((ci * TO + t) * MB + b)];
            }
        }
    }
    *mel = m;
    *n_frames = (int) TO;
    return true;
}

// ---------------------------------------------------------------------------
// Stage 2/4: a BigVGAN generator
// ---------------------------------------------------------------------------

static int aud_get_padding(int k, int d) { return (k * d - d) / 2; }

static struct ggml_tensor * aud_act1d(
    struct ggml_context * ctx, struct ltx2_audio_vae * a, struct ggml_tensor * x,
    const aud_act_w & act
) {
    x = ltx2_audio_antialias_up(ctx, x, a->up_kernel);
    if (!x) { return nullptr; }
    if (act.a_eff && act.inv_b_eff) {
        // Exact 5-op SnakeBeta pattern matched by ggml-vulkan's fused
        // pipeline_snake_f32 shader: x + sin(x * a_eff)^2 * inv_b_eff.
        if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
        struct ggml_tensor * s = ggml_sin(ctx, ggml_mul(ctx, x, act.a_eff));
        x = ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, s), act.inv_b_eff));
    } else {
        x = ltx2_audio_snake_beta(ctx, x, act.alpha, act.beta, a->cfg.snake_logscale);
    }
    if (!x) { return nullptr; }
    return ltx2_audio_antialias_down(ctx, x, act.filt);
}

static struct ggml_tensor * aud_generator(
    struct ggml_context * ctx, struct ltx2_audio_vae * a, struct ggml_tensor * x,
    const aud_gen_w & g
) {
    x = aud_conv1d(ctx, x, g.conv_pre.w, g.conv_pre.b, 1, 3, 1);
    if (!x) { return nullptr; }
    const size_t n_k = g.rkern.size();
    for (size_t i = 0; i < g.ups.size(); i++) {
        if (g.ups[i].w_t) {
            x = aud_conv_transpose_1d_ex(ctx, x, g.ups[i].w_t, g.ups[i].b,
                                         g.ups[i].k, g.ups[i].cout,
                                         g.rates[i], (g.ukern[i] - g.rates[i]) / 2);
        } else {
            x = ltx2_audio_conv_transpose_1d(ctx, x, g.ups[i].w, g.ups[i].b,
                                             g.rates[i], (g.ukern[i] - g.rates[i]) / 2);
        }
        if (!x) { return nullptr; }
        struct ggml_tensor * acc = nullptr;
        for (size_t j = 0; j < n_k; j++) {
            const aud_amp_w & amp = g.rb[i * n_k + j];
            struct ggml_tensor * h = x;
            for (size_t l = 0; l < amp.dil.size(); l++) {
                struct ggml_tensor * t = aud_act1d(ctx, a, h, amp.a1[l]);
                if (t) {
                    t = aud_conv1d(ctx, t, amp.c1[l].w, amp.c1[l].b, 1,
                                   aud_get_padding(amp.kernel, amp.dil[l]), amp.dil[l]);
                }
                if (t) { t = aud_act1d(ctx, a, t, amp.a2[l]); }
                if (t) {
                    t = aud_conv1d(ctx, t, amp.c2[l].w, amp.c2[l].b, 1,
                                   aud_get_padding(amp.kernel, 1), 1);
                }
                if (!t) { return nullptr; }
                h = ggml_add(ctx, h, t);
            }
            acc = acc ? ggml_add(ctx, acc, h) : h;
        }
        x = ggml_scale(ctx, acc, 1.0f / (float) n_k);
    }
    if (g.apply_act_post) {
        x = aud_act1d(ctx, a, x, g.act_post);
        if (!x) { return nullptr; }
    }
    x = aud_conv1d(ctx, x, g.conv_post.w, g.conv_post.b, 1, 3, 1);
    if (!x) { return nullptr; }
    // NO FINAL ACTIVATION when use_tanh_at_final is 0, which is what BOTH
    // generators carry. This used to be a clamp to [-1, 1], on the reading that
    // upstream BigVGAN's `else` arm is `torch.clamp(x, -1, 1)`. LTX-2 does not
    // inherit that arm: `LTX2Vocoder.forward` applies tanh for
    // `final_act_fn == "tanh"`, clamp for `"clamp"`, and NOTHING otherwise, and
    // `LTX2VocoderWithBWE.__init__` passes `final_act_fn=None` /
    // `bwe_final_act_fn=None` -- so `"clamp"` is a state the LTX-2 port has and
    // deliberately does not select. The single clamp in this pipeline is
    // `torch.clamp(residual + skip, -1, 1)` at the very end of the BWE forward,
    // which ltx2_audio_extend still applies.
    //
    // Clamping here was inert in practice and is corrected on principle rather
    // than on a measured delta: on the real weights the stage-1 vocoder's peak
    // is 0.2229 at a unit-rms latent and still only 0.9916 at 4x that, so the
    // old clamp never fired at any level this model produces. It mattered more
    // as a clamp on the BWE RESIDUAL, which is a correction and not a waveform.
    return g.use_tanh ? ggml_tanh(ctx, x) : x;
}

bool ltx2_audio_vocode(struct ltx2_audio_vae * a, const float * mel, int n_frames,
                       float ** pcm, int * n_frames_out) {
    if (!a || !mel || !pcm || !n_frames_out || n_frames < 1) {
        fprintf(stderr, "ltx2_audio_vocode: vae, mel, pcm, n_frames_out are all required and the "
                        "mel must have at least one frame\n");
        return false;
    }
    *pcm = nullptr;
    *n_frames_out = 0;
    const struct ltx2_audio_config & c = a->cfg;
    const int IC = c.channels * c.mel_bins;

    aud_run run;
    if (!run.begin(32768)) {
        fprintf(stderr, "ltx2_audio_vocode: could not allocate the graph context\n");
        return false;
    }
    struct ggml_context * ctx = run.ctx;
    struct ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_frames, IC);
    ggml_set_input(inp);
    // The caller's buffer is [IC, T] with IC fastest; the conv wants [T, IC].
    std::vector<float> in((size_t) IC * (size_t) n_frames);
    for (int t = 0; t < n_frames; t++) {
        for (int i = 0; i < IC; i++) { in[(size_t) i * n_frames + t] = mel[(size_t) t * IC + i]; }
    }

    struct ggml_tensor * y = aud_generator(ctx, a, inp, a->voc);
    if (!y) {
        fprintf(stderr, "ltx2_audio_vocode: the vocoder graph failed to build\n");
        return false;
    }
    ggml_set_output(y);

    std::vector<float> out;
    if (!run.compute(y, a, { { inp, in.data() } }, out)) {
        fprintf(stderr, "ltx2_audio_vocode: the vocoder graph failed to run\n");
        return false;
    }
    const int64_t N = y->ne[0];
    if (y->ne[1] != c.channels || N != (int64_t) n_frames * c.hop_length) {
        fprintf(stderr, "ltx2_audio_vocode: the vocoder emitted [%lld,%lld], expected [%lld,%d] "
                        "(one mel frame is one hop of %d samples)\n",
                (long long) N, (long long) y->ne[1],
                (long long) n_frames * c.hop_length, c.channels, c.hop_length);
        return false;
    }
    float * p = (float *) malloc((size_t) N * c.channels * sizeof(float));
    if (!p) { return false; }
    for (int64_t n = 0; n < N; n++) {
        for (int ci = 0; ci < c.channels; ci++) {
            p[(size_t) (n * c.channels + ci)] = out[(size_t) (ci * N + n)];
        }
    }
    *pcm = p;
    *n_frames_out = (int) N;
    return true;
}

// ---------------------------------------------------------------------------
// Stage 3+5: mel with the stored basis, then the BWE residual
// ---------------------------------------------------------------------------

void ltx2_audio_interpolate(const float * in, int n, int ch, int ratio, float * out) {
    if (!in || !out || n < 1 || ch < 1 || ratio < 1) { return; }
    // THIS FILTER IS NO LONGER AN OPEN BINARY.
    //
    // Every earlier report recorded that "no shipped config says which
    // band-limited interpolator the reference rebuilds the low band with", so
    // this used to be a 32-tap Hann-tapered sinc chosen for unity DC gain.
    // `LTX2VocoderWithBWE.__init__` names it exactly:
    //     self.resampler = UpSample1d(ratio=output_sr // input_sr,
    //                                 window_type="hann", persistent=False)
    // and `UpSample1d.__init__`'s hann arm (diffusers pipelines/ltx2/vocoder.py)
    // is, verbatim:
    //     rolloff = 0.99; lowpass_filter_width = 6
    //     width       = ceil(lowpass_filter_width / rolloff)          # 7
    //     kernel_size = 2 * width * ratio + 1                         # 43 at 3x
    //     pad         = width                                         # 7
    //     pad_left    = 2 * width * ratio                             # 42
    //     pad_right   = kernel_size - ratio                           # 40
    //     time_axis   = (arange(kernel_size) / ratio - width) * rolloff
    //     window      = cos(clamp(time_axis, +-6) * pi / 6 / 2) ** 2
    //     filter      = sinc(time_axis) * window * rolloff / ratio
    // and `forward` is `pad(x, (pad, pad), mode="replicate")`, then
    // `ratio * conv_transpose1d(x, filter, stride=ratio)`, then
    // `[..., pad_left : -pad_right]`.
    //
    // Written out as a direct sum: the padded input is x[j] for j in
    // [-pad, n-1+pad] (replicate), the transposed convolution puts x[j] at
    // output offset (j + pad)*ratio, and the trim removes pad_left. So final
    // sample k reads tap  k - j*ratio + pad_left - pad*ratio
    //                  =  k - j*ratio + width*ratio,
    // which is the filter's CENTRE when k == j*ratio. The j that reach a tap in
    // [0, ksize) are exactly j in [-pad, ...], so the clamp below IS the
    // reference's replicate pad and nothing falls outside it.
    //
    // It is NOT normalised to unity DC gain. The reference's own gain is
    // `ratio * sum(filter over one phase)`, which is 0.99998 at 3x rather than
    // 1, and forcing it to 1 is a 2e-5 change that would put this back off the
    // reference for no benefit. The old filter differed from this one by
    // relative L2 0.0511 on the real stage-1 waveform.
    const double rolloff = 0.99;
    const int    lpw     = 6;
    const int    width   = (int) ceil((double) lpw / rolloff);
    const int    ksize   = 2 * width * ratio + 1;
    std::vector<double> filt((size_t) ksize);
    for (int i = 0; i < ksize; i++) {
        const double ta = ((double) i / (double) ratio - (double) width) * rolloff;
        const double tc = ta < -(double) lpw ? -(double) lpw : (ta > (double) lpw ? (double) lpw : ta);
        const double win = pow(cos(tc * M_PI / (double) lpw / 2.0), 2.0);
        const double s = fabs(ta) < 1e-12 ? 1.0 : sin(M_PI * ta) / (M_PI * ta);
        filt[(size_t) i] = s * win * rolloff / (double) ratio;
    }
    const int cc = ch > 8 ? 8 : ch;
    for (int64_t k = 0; k < (int64_t) n * ratio; k++) {
        double acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        // tap index is k - j*ratio + width*ratio; j spans at most ksize/ratio+1.
        const int64_t jc = k / (int64_t) ratio;
        for (int64_t j = jc - width - 1; j <= jc + width + 1; j++) {
            const int64_t ti = k - j * (int64_t) ratio + (int64_t) width * ratio;
            if (ti < 0 || ti >= ksize) { continue; }
            const double w = filt[(size_t) ti];
            // `mode="replicate"` on both sides of the reference's pad.
            const int64_t jj = j < 0 ? 0 : (j > n - 1 ? n - 1 : j);
            for (int cix = 0; cix < cc; cix++) { acc[cix] += w * (double) in[(size_t) jj * ch + cix]; }
        }
        for (int cix = 0; cix < cc; cix++) {
            out[(size_t) k * ch + cix] = (float) ((double) ratio * acc[cix]);
        }
    }
}

// The stored-basis mel of an interleaved PCM buffer, as [C*mel_bins, T].
static bool aud_mel_of_pcm(struct ltx2_audio_vae * a, const float * pcm, int n_frames,
                           std::vector<float> & mel, int & T) {
    const struct ltx2_audio_config & c = a->cfg;
    const int n_fft = c.bwe_n_fft, hop = c.bwe_hop_length, CH = c.channels;
    // THE STFT IS CAUSAL, and this is the reference, not a convention.
    //
    // `CausalSTFT.forward` (diffusers `pipelines/ltx2/vocoder.py`) is
    //     left_pad = max(0, window_length - hop_length)   # 512 - 80 = 432
    //     waveform = F.pad(waveform, (left_pad, 0))       # LEFT only, ZEROS
    //     spec = conv1d(waveform, forward_basis, stride=hop_length)
    // -- a left-only zero pad, so frame t sees exactly [t*hop - 432, t*hop + 80),
    // i.e. only the past. This file previously ran the ordinary non-causal
    // `torch.stft` convention instead: a REFLECT pad of n_fft/2 = 256 on BOTH
    // sides, centring frame t on t*hop.
    //
    // Measured against the reference on the real weights (probes/refaudio.py),
    // the two mels are the SAME SIGNAL OFFSET BY TWO FRAMES: same-index relative
    // L2 0.1292, best at shift +2 with 0.0156, and the residual there is the
    // remaining 16-sample centre offset. A two-frame (20 ms) slip in the mel the
    // bandwidth extender is conditioned on is what drove the whole pcm48 stage
    // to relative L2 0.3685 / cosine 0.9326 while the VAE decoder (0.000000) and
    // the stage-1 vocoder (1.4e-5) were already exact.
    const int left_pad = n_fft > hop ? n_fft - hop : 0;
    if (n_frames < n_fft - left_pad) {
        fprintf(stderr, "ltx2_audio_extend: %d frames is shorter than the %d samples one causal "
                        "STFT frame needs\n", n_frames, n_fft - left_pad);
        return false;
    }
    // The reference pads the vocoder output up to a whole number of hops before
    // framing it (`LTX2VocoderWithBWE.forward` step 1). n_frames is always a
    // multiple of the 160-sample vocoder hop and 80 divides 160, so `rem` is
    // always 0 here -- it is written out anyway so the framing does not silently
    // depend on that coincidence.
    const int rem = n_frames % hop;
    const int n_pad_r = rem ? hop - rem : 0;
    const int NN = n_frames + n_pad_r;
    T = (NN + left_pad - n_fft) / hop + 1;

    const int NP = NN + left_pad;
    std::vector<float> padded((size_t) NP * CH, 0.0f);
    for (int i = 0; i < n_frames; i++) {
        for (int ci = 0; ci < CH; ci++) {
            padded[(size_t) ci * NP + left_pad + i] = pcm[(size_t) i * CH + ci];
        }
    }

    aud_run run;
    if (!run.begin(256)) { return false; }
    struct ggml_context * ctx = run.ctx;
    struct ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NP, CH);
    ggml_set_input(inp);

    const int n_freq = n_fft / 2 + 1;
    struct ggml_tensor * ft = aud_conv1d_shared(ctx, inp, a->stft_basis, hop, 0);
    if (!ft) { return false; }
    const int64_t nT = ft->ne[0] / (2 * n_freq);
    ft = ggml_reshape_3d(ctx, ft, 2 * n_freq, nT, CH);
    struct ggml_tensor * re = ggml_cont(ctx, ggml_view_3d(ctx, ft, n_freq, nT, CH,
                                                          ft->nb[1], ft->nb[2], 0));
    struct ggml_tensor * im = ggml_cont(ctx, ggml_view_3d(ctx, ft, n_freq, nT, CH,
                                                          ft->nb[1], ft->nb[2],
                                                          (size_t) n_freq * ft->nb[0]));
    struct ggml_tensor * mag = ggml_sqrt(ctx, ggml_add(ctx, ggml_sqr(ctx, re), ggml_sqr(ctx, im)));
    struct ggml_tensor * y = ggml_mul_mat(ctx, aud_f32(ctx, a->mel_basis),
                                          ggml_reshape_2d(ctx, mag, n_freq, nT * CH));
    aud_set_exact_f32_matmul(y);
    y = ggml_log(ctx, ggml_clamp(ctx, y, c.mel_clip, 3.4e38f));   // [mel_bins, nT*CH]
    ggml_set_output(y);

    std::vector<float> out;
    if (!run.compute(y, a, { { inp, padded.data() } }, out)) { return false; }
    if ((int) nT < T) { T = (int) nT; }

    mel.assign((size_t) c.mel_bins * CH * (size_t) T, 0.0f);
    for (int t = 0; t < T; t++) {
        for (int ci = 0; ci < CH; ci++) {
            for (int b = 0; b < c.mel_bins; b++) {
                mel[(size_t) t * (c.mel_bins * CH) + ci * c.mel_bins + b] =
                    out[(size_t) ((ci * nT + t) * c.mel_bins + b)];
            }
        }
    }
    return true;
}

bool ltx2_audio_extend(struct ltx2_audio_vae * a, const float * pcm16, int n_frames16,
                       float ** pcm_out, int * n_frames_out) {
    if (!a || !pcm16 || !pcm_out || !n_frames_out || n_frames16 < 1) {
        fprintf(stderr, "ltx2_audio_extend: vae, pcm16, pcm_out and n_frames_out are all required\n");
        return false;
    }
    *pcm_out = nullptr;
    *n_frames_out = 0;
    const struct ltx2_audio_config & c = a->cfg;
    const int ratio = c.output_sample_rate / c.sample_rate;
    if (ratio < 1 || ratio * c.sample_rate != c.output_sample_rate) {
        fprintf(stderr, "ltx2_audio_extend: %d -> %d is not an integer rate change\n",
                c.sample_rate, c.output_sample_rate);
        return false;
    }

    std::vector<float> mel;
    int T = 0;
    if (!aud_mel_of_pcm(a, pcm16, n_frames16, mel, T)) { return false; }

    const int IC = c.channels * c.mel_bins;
    aud_run run;
    if (!run.begin(32768)) {
        fprintf(stderr, "ltx2_audio_extend: could not allocate the graph context\n");
        return false;
    }
    struct ggml_context * ctx = run.ctx;
    struct ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, IC);
    ggml_set_input(inp);
    std::vector<float> in((size_t) IC * (size_t) T);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < IC; i++) { in[(size_t) i * T + t] = mel[(size_t) t * IC + i]; }
    }
    struct ggml_tensor * y = aud_generator(ctx, a, inp, a->bwe);
    if (!y) {
        fprintf(stderr, "ltx2_audio_extend: the BWE graph failed to build\n");
        return false;
    }
    ggml_set_output(y);

    std::vector<float> out;
    if (!run.compute(y, a, { { inp, in.data() } }, out)) {
        fprintf(stderr, "ltx2_audio_extend: the BWE graph failed to run\n");
        return false;
    }
    const int64_t NR = y->ne[0];

    const int64_t N48 = (int64_t) n_frames16 * ratio;

    // THE EVIDENCE THAT THE OUTPUT IS ACTUALLY AT output_sample_rate.
    //
    // NR is the ONLY quantity in this chain that the generator decides. N48 is
    // arithmetic -- n_frames16 * ratio, both of which the caller and the config
    // already fixed -- so comparing N48 against anything derived from n_frames16
    // and ratio proves arithmetic, not rate. (A refusal in ltx2_audio_decode did
    // exactly that until the final review: all three of its clauses were true by
    // construction, and NR, the one number that could contradict it, was
    // computed here and used only as a silent loop bound.)
    //
    // If the generator emits FEWER than N48 samples, the tail of the returned
    // buffer is pure interpolation with no residual added -- a band-limited 16
    // kHz signal wearing a 48 kHz label for however long the shortfall lasts.
    // That is inaudible to every shape, finiteness and non-degeneracy check in
    // this repo and to a rough RMS floor, because interpolation preserves
    // energy. So it is refused here, at the one place the number exists.
    //
    // NR > N48 is expected and fine: the BWE frames the mel, so it emits
    // T*upsample_total samples and the span beyond the 3x is the STFT's tail.
    if (NR < N48) {
        fprintf(stderr,
                "ltx2_audio_extend: the bandwidth extender produced %lld samples per channel "
                "but %d input frames at a %dx rate change need %lld. The last %lld sample(s) "
                "would be interpolation with no high band added -- 16 kHz content under a %d Hz "
                "label. Refusing rather than returning a buffer whose tail is not at the rate "
                "it claims.\n",
                (long long) NR, n_frames16, ratio, (long long) N48, (long long) (N48 - NR),
                c.output_sample_rate);
        return false;
    }

    float * p = (float *) malloc((size_t) N48 * c.channels * sizeof(float));
    if (!p) { return false; }
    ltx2_audio_interpolate(pcm16, n_frames16, c.channels, ratio, p);

    if (!c.bwe_is_residual) {
        fprintf(stderr, "ltx2_audio_extend: `ltx2.audio.bwe.is_residual` is 0, but this decoder "
                        "only knows the residual form (measured: 0.02%% of the generator's energy "
                        "is below 1 kHz)\n");
        free(p);
        return false;
    }
    // The BWE frames the mel, so it emits T*upsample_total samples; the useful
    // span is the 3x of the input. Anything beyond it is the STFT's tail.
    // NR >= N48 is guaranteed by the refusal above, so every returned sample
    // carries a residual -- the `n < NR` bound is gone deliberately, because a
    // silently truncated loop is exactly how the shortfall used to hide.
    for (int64_t n = 0; n < N48; n++) {
        for (int ci = 0; ci < c.channels; ci++) {
            float v = p[(size_t) (n * c.channels + ci)] + out[(size_t) (ci * NR + n)];
            if (v < -1.0f) { v = -1.0f; }
            if (v >  1.0f) { v =  1.0f; }
            p[(size_t) (n * c.channels + ci)] = v;
        }
    }
    *pcm_out = p;
    *n_frames_out = (int) N48;
    return true;
}

// ---------------------------------------------------------------------------
// The whole chain
// ---------------------------------------------------------------------------

bool ltx2_audio_decode(struct ltx2_audio_vae * a, struct ggml_tensor * latent,
                       struct llama_audio ** out) {
    if (!a || !latent || !out) {
        fprintf(stderr, "ltx2_audio_decode: vae, latent and out are all required\n");
        return false;
    }
    *out = nullptr;

    // Both preconditions are reported before returning, so neither can mask
    // the other -- in a diagnostic or in a test.
    const int missing = ltx2_audio_missing_preconditions(a);
    if (missing & LTX2_AUDIO_NEEDS_LATENT_SPACE) {
        fprintf(stderr, "ltx2_audio_decode: the latent space was never declared; call "
                        "ltx2_audio_set_latent_space.\n");
    }
    if (missing & LTX2_AUDIO_NEEDS_BANDWIDTH) {
        fprintf(stderr, "ltx2_audio_decode: whether to run bandwidth extension was never declared; "
                        "call ltx2_audio_set_bandwidth_extension. The two answers differ in OUTPUT "
                        "SAMPLE RATE (%d vs %d) as well as content, so a default would produce a "
                        "WAV header that disagrees with what the caller believes it asked for.\n",
                a->cfg.sample_rate, a->cfg.output_sample_rate);
    }
    if (missing) { return false; }

    float * mel = nullptr;
    int T = 0;
    if (!ltx2_audio_decode_mel(a, latent, &mel, &T)) { return false; }

    float * pcm = nullptr;
    int n16 = 0;
    const bool ok = ltx2_audio_vocode(a, mel, T, &pcm, &n16);
    free(mel);
    if (!ok) { return false; }

    int n_out = n16, sr = a->cfg.sample_rate;
    if (a->bwe_on) {
        float * hi = nullptr;
        int n48 = 0;
        if (!ltx2_audio_extend(a, pcm, n16, &hi, &n48)) { free(pcm); return false; }
        free(pcm);
        pcm = hi;
        n_out = n48;
        sr = a->cfg.output_sample_rate;

        // THE 48 kHz LABEL IS ASSERTED IN ltx2_audio_extend, NOT HERE.
        //
        // `sr` above is a label; the SAMPLES are whatever the extender produced.
        // Stamping 48000 into a WAV header over a buffer that is still at 16 kHz
        // is completely invisible downstream -- the file plays, three times too
        // fast, and every shape, finiteness and non-degeneracy check in this
        // repo stays green.
        //
        // A refusal used to sit here comparing `n48` against `n16 * ratio` with
        // the ratio re-derived from the same config. It could not fire: extend
        // DEFINES its output length as exactly n_frames16 * ratio using that
        // same ratio, having already refused a non-integer one. All three
        // clauses were true by construction -- the twenty-first instance of this
        // branch's signature pattern, inside a check written specifically to
        // prevent its own failure mode.
        //
        // The real evidence is the generator's own output length, which only
        // exists inside ltx2_audio_extend, and that is where it is now compared
        // (search: "THE EVIDENCE THAT THE OUTPUT IS ACTUALLY AT"). Duplicating a
        // by-construction restatement of it here would add green output and no
        // rejection power, so it is deliberately absent.
    }

    struct llama_audio * au = (struct llama_audio *) calloc(1, sizeof(struct llama_audio));
    if (!au) { free(pcm); return false; }
    au->samples     = pcm;
    au->n_frames    = n_out;
    au->n_channels  = a->cfg.channels;
    au->sample_rate = sr;
    *out = au;
    return true;
}

void ltx2_free_audio(struct llama_audio * audio) {
    if (!audio) { return; }
    free(audio->samples);
    free(audio);
}

double ltx2_audio_duration(const struct llama_audio * audio) {
    if (!audio || audio->sample_rate <= 0) { return 0.0; }
    return (double) audio->n_frames / (double) audio->sample_rate;
}

// ---------------------------------------------------------------------------
// Serialisation
// ---------------------------------------------------------------------------

static void aud_put_u32(unsigned char * p, uint32_t v) {
    p[0] = (unsigned char) (v & 0xff);
    p[1] = (unsigned char) ((v >> 8) & 0xff);
    p[2] = (unsigned char) ((v >> 16) & 0xff);
    p[3] = (unsigned char) ((v >> 24) & 0xff);
}
static void aud_put_u16(unsigned char * p, uint16_t v) {
    p[0] = (unsigned char) (v & 0xff);
    p[1] = (unsigned char) ((v >> 8) & 0xff);
}

float ltx2_audio_export_gain(const float * samples, size_t n) {
    if (!samples || n == 0) { return 1.0f; }
    float peak = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float a = fabsf(samples[i]);
        // NaN compares false against everything, so it never becomes the peak
        // and cannot turn the gain into NaN and silence the whole track.
        if (a > peak) { peak = a; }
    }
    if (!(peak >= 1.0f)) { return 1.0f; }   // untouched, and bit-exact
    return LTX2_AUDIO_EXPORT_CEILING / peak;
}

unsigned char * ltx2_audio_to_wav(const struct llama_audio * audio, size_t * n_bytes) {
    if (!audio || !audio->samples || audio->n_frames < 0 || audio->n_channels < 1 ||
        audio->sample_rate <= 0) {
        return nullptr;
    }
    const size_t n_samp = (size_t) audio->n_frames * (size_t) audio->n_channels;
    const size_t data_n = n_samp * 2;
    const size_t total  = 44 + data_n;
    unsigned char * buf = (unsigned char *) malloc(total);
    if (!buf) { return nullptr; }
    memcpy(buf, "RIFF", 4);
    aud_put_u32(buf + 4, (uint32_t) (total - 8));
    memcpy(buf + 8, "WAVEfmt ", 8);
    aud_put_u32(buf + 16, 16);
    aud_put_u16(buf + 20, 1);                                   // PCM
    aud_put_u16(buf + 22, (uint16_t) audio->n_channels);
    aud_put_u32(buf + 24, (uint32_t) audio->sample_rate);
    aud_put_u32(buf + 28, (uint32_t) (audio->sample_rate * audio->n_channels * 2));
    aud_put_u16(buf + 32, (uint16_t) (audio->n_channels * 2));
    aud_put_u16(buf + 34, 16);
    memcpy(buf + 36, "data", 4);
    aud_put_u32(buf + 40, (uint32_t) data_n);
    // EXPORT HEADROOM. 1.0f for anything that did not reach full scale, so the
    // overwhelming majority of tracks are quantised from exactly the samples
    // the decoder produced. See ltx2_audio_export_gain.
    const float g = ltx2_audio_export_gain(audio->samples, n_samp);
    for (size_t i = 0; i < n_samp; i++) {
        float f = audio->samples[i] * g;
        if (f < -1.0f) { f = -1.0f; }
        if (f >  1.0f) { f =  1.0f; }
        int v = (int) lrintf(f * 32767.0f);
        if (v < -32768) { v = -32768; }
        if (v >  32767) { v =  32767; }
        aud_put_u16(buf + 44 + i * 2, (uint16_t) (int16_t) v);
    }
    if (n_bytes) { *n_bytes = total; }
    return buf;
}

char * ltx2_audio_to_wav_base64(const struct llama_audio * audio) {
    size_t n = 0;
    unsigned char * wav = ltx2_audio_to_wav(audio, &n);
    if (!wav) { return nullptr; }
    static const char * T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const size_t out_n = 4 * ((n + 2) / 3);
    char * out = (char *) malloc(out_n + 1);
    if (!out) { free(wav); return nullptr; }
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t b0 = wav[i];
        const uint32_t b1 = (i + 1 < n) ? wav[i + 1] : 0;
        const uint32_t b2 = (i + 2 < n) ? wav[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out[o++] = T[(v >> 18) & 0x3f];
        out[o++] = T[(v >> 12) & 0x3f];
        out[o++] = (i + 1 < n) ? T[(v >> 6) & 0x3f] : '=';
        out[o++] = (i + 2 < n) ? T[v & 0x3f]        : '=';
    }
    out[o] = '\0';
    free(wav);
    return out;
}

// ---------------------------------------------------------------------------
// Synchronized Audio Stream TaylorSeer Extrapolation
// ---------------------------------------------------------------------------

bool ltx2_audio_taylor_extrapolate(const float * const * history_ptrs,
                                   const float * weights,
                                   int n_knots,
                                   size_t n_audio,
                                   float * audio_out) {
    if (!history_ptrs || !weights || !audio_out || n_knots < 1 || n_knots > 4) {
        return false;
    }
    for (int k = 0; k < n_knots; ++k) {
        if (!history_ptrs[k]) {
            return false;
        }
    }
    for (size_t i = 0; i < n_audio; ++i) {
        double acc = 0.0;
        for (int k = 0; k < n_knots; ++k) {
            acc += (double) weights[k] * (double) history_ptrs[k][i];
        }
        const float val = (float) acc;
        if (!std::isfinite(val)) {
            return false;
        }
        audio_out[i] = val;
    }
    return true;
}
