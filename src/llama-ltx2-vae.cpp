// LTX-2.5 conv video VAE decoder: latent -> RGB frames, one forward pass.
//
// WHY THIS IS A SEPARATE FILE FROM src/llama-vae.cpp
//
// The shared 3-D VAE helpers there were written for Wan/Qwen-Image, and two of
// their behaviours are wrong for LTX in ways that produce a plausible video
// rather than an error:
//
//   * `vae_causal_conv3d` (src/llama-vae.cpp:882) ZERO-pads the temporal
//     axis via ggml_pad_ext. LTX REPLICATES -- and this checkpoint's own config
//     says `causal_decoder: false`, so it replicates the first frame (k-1)/2
//     times on the left and the last frame (k-1)/2 times on the right, rather
//     than the (k-1)-on-the-left causal pad. Zero padding only affects the
//     boundary frames, so it decodes to a video that looks fine.
//   * `pixel_shuffle` (src/llama-upscale.cpp:180) is documented in its own
//     comment as a placeholder that approximates depth-to-space with a
//     nearest-neighbour upscale. All four of this decoder's upsamples ARE
//     depth-to-space, and a nearest-neighbour stand-in would blur every one of
//     them while still producing frames.
//
// Rather than change the shared helpers (Wan/Qwen-Image depend on exactly the
// behaviour they have, and llama-dit.cpp is off limits for this task),
// this file carries LTX-specific versions: ltx2_vae_conv3d with replicate
// padding, and ltx2_vae_depth_to_space, a real one.
//
// ARCHITECTURE. Read off the checkpoint's own config (safetensors header
// metadata key "config", carried into the GGUF verbatim as `ltx2.vae.config`
// and in extracted form as the other `ltx2.vae.*` keys):
//
//   CausalVideoAutoencoder, norm_layer "pixel_norm" (x / sqrt(mean(x^2)+1e-8)
//   over channels -- a parameter-free RMSNorm, which is why the checkpoint
//   carries no norm weights), causal_decoder false, timestep_conditioning
//   false, scaling_factor 1.0, patch_size 4.
//
//   conv_in(128 -> 1024)
//   res x2 @1024 | up(2,2,2)/2 | res x2 @512 | up(2,2,2)/1 | res x4 @512
//                | up(2,1,1)/2 | res x6 @256 | up(1,2,2)/2 | res x4 @128
//   pixel_norm -> SiLU -> conv_out(128 -> 48) -> unpatchify(4)
//
// The block list is the config's `decoder_blocks` walked in REVERSE (it is
// written in encoder order); the converter rebuilds it that way and aborts if
// it disagrees with the weight shapes.
//
// Layout convention matches src/llama-vae.cpp: activations are
// [W, H, T, C] with W fastest, which is exactly ggml_conv_3d's documented
// `b: [N*IC, ID, IH, IW]` for N = 1.

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <map>
#include <tuple>

// ---------------------------------------------------------------------------
// Graph primitives
// ---------------------------------------------------------------------------

// The conv weights arrive BF16 (that is what the converter writes) and the conv
// stack is F32 throughout, so every weight needed widening somewhere. It used to
// happen INSIDE the graph, as one ggml_cast per weight per graph.
//
// WHY THAT WAS FATAL ON VULKAN, MEASURED. ggml-vulkan's supports_op accepts
// GGML_OP_CPY for F32->{F16,BF16,...} and {F16,quants}->F32, and for src==dst.
// BF16->F32 is in neither list, so all 84 casts were REFUSED by the device.
// ggml_backend_sched then expands the CPU assignment along the graph to keep the
// number of splits down, and the decoder is a strict chain with a refused cast at
// the head of each of its 42 convs -- so the whole thing collapsed onto the CPU.
// The per-node census in ltx2_gpu_run measured it exactly: `Vulkan0 supports 955
// of 1093 nodes; 955 supported nodes were still scheduled off it`, placement
// `CPU=1093`. THE VIDEO VAE DECODE HAS NEVER RUN ON A GPU ON A VULKAN HOST. The
// "video VAE decode on Vulkan0 ... 1.35 GiB device-resident" line every render
// logs is about where the WEIGHTS live, not about where the arithmetic happens.
//
// The fix is to not ask a backend to do the widening at all: it happens once, on
// the host, at load. BF16 -> F32 is exact (BF16 is a truncated F32), so this
// computes the identical numbers the in-graph cast produced -- the graph's
// arithmetic is unchanged, only its placement.
// `dst_type` is F32 for the shipped path. LLAMA_LTX2_VAE_F16=1 asks for F16
// CONV WEIGHTS instead -- see vae_conv_weight_type for what that buys and costs.
// Biases stay F32 either way: they are added after the GEMM and are 1/KD*KH*KW of
// the bytes, so narrowing them saves nothing and only loses precision.
static bool vae_widen_to(struct ggml_context * dst_ctx, enum ggml_type dst_type,
                         struct ggml_tensor * src, struct ggml_tensor ** out) {
    *out = nullptr;
    if (!src) { return true; }
    if (src->type == dst_type) { *out = src; return true; }

    struct ggml_tensor * t = ggml_new_tensor_4d(dst_ctx, dst_type,
                                                src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
    if (!t) { return false; }
    ggml_set_name(t, ggml_get_name(src));

    const int64_t n = ggml_nelements(src);

    // Everything lands in F32 first -- BF16 -> F32 is exact and F16 -> F32 is
    // exact -- and is then narrowed once if F16 was asked for. One rounding, not
    // two.
    std::vector<float> tmp((size_t) n);
    if (src->type == GGML_TYPE_BF16) {
        const uint16_t * s = (const uint16_t *) src->data;
        for (int64_t i = 0; i < n; i++) {
            const uint32_t bits = (uint32_t) s[i] << 16;
            memcpy(&tmp[i], &bits, sizeof(float));
        }
    } else if (src->type == GGML_TYPE_F16) {
        const ggml_fp16_t * s = (const ggml_fp16_t *) src->data;
        for (int64_t i = 0; i < n; i++) { tmp[i] = ggml_fp16_to_fp32(s[i]); }
    } else if (src->type == GGML_TYPE_F32) {
        memcpy(tmp.data(), src->data, (size_t) n * sizeof(float));
    } else {
        return false;
    }

    if (dst_type == GGML_TYPE_F32) {
        memcpy(t->data, tmp.data(), (size_t) n * sizeof(float));
    } else if (dst_type == GGML_TYPE_F16) {
        ggml_fp16_t * d16 = (ggml_fp16_t *) t->data;
        for (int64_t i = 0; i < n; i++) { d16[i] = ggml_fp32_to_fp16(tmp[i]); }
    } else {
        return false;
    }

    *out = t;
    return true;
}

// F32 (shipped) or F16 for the conv WEIGHTS, which is what ggml_conv_3d types
// its im2col from -- so this one choice sets the width of the largest
// intermediate in the whole pipeline (163 GiB of im2col at 768x512) and the
// operand type of the GEMM that is 52.8% of the decode.
static enum ggml_type vae_conv_weight_type(void) {
    const char * e = getenv("LLAMA_LTX2_VAE_F16");
    if (e && e[0] && e[0] != '0') { return GGML_TYPE_F16; }
    return GGML_TYPE_F32;
}

// ggml_conv_3d's lowering, mirrored here for ONE reason: to reach the MUL_MAT it
// builds and ask for an F32 ACCUMULATOR.
//
// ggml-vulkan picks the accumulator from `prec`: an F16 x F16 matmul at
// GGML_PREC_DEFAULT gets pipeline_matmul_f16.f16acc, i.e. it sums in fp16. The
// conv's K is IC*KD*KH*KW -- thousands of terms -- and summing thousands of
// terms in fp16 is not a precision tradeoff, it is a wrong answer: measured, an
// F16-weight decode came out at max |delta| 36 against a bar of 1, with 71.8% of
// bytes differing. With GGML_PREC_F32 the same call gets .f32acc.
//
// This is a copy of ggml_conv_3d (ggml.c) with one line added. It is kept
// literal, in the same order and with the same reshapes, so it can be diffed
// against the original when ggml moves.
//
// For F32 weights this is a strict no-op: ggml_vk_get_mul_mat_mat_pipeline
// returns pipeline_matmul_f32 for F32 x F32 before it ever reads `prec`, and the
// CPU backend ignores prec entirely. The shipped path is byte-for-byte what it
// was.
static struct ggml_tensor * vae_conv_3d_f32acc(
        struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b, int64_t IC) {
    struct ggml_tensor * im2col = ggml_im2col_3d(ctx, a, b, IC, 1, 1, 1, 0, 0, 0, 1, 1, 1, a->type);
    if (!im2col) { return nullptr; }

    const int64_t OC = a->ne[3] / IC;
    const int64_t N  = b->ne[3] / IC;
    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                                im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2] * IC), OC));
    if (!result) { return nullptr; }
    ggml_mul_mat_set_prec(result, GGML_PREC_F32);          // <-- the one added line

    const int64_t OD = im2col->ne[3] / N;
    result = ggml_reshape_4d(ctx, result, im2col->ne[1]*im2col->ne[2], OD, N, OC);
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], OD, OC * N);
    return result;
}

struct ggml_tensor * ltx2_vae_pad_time_replicate(
    struct ggml_context * ctx, struct ggml_tensor * x, int left, int right
) {
    if (!x || (left <= 0 && right <= 0)) {
        return x;
    }
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];

    struct ggml_tensor * first = ggml_cont(ctx, ggml_view_4d(ctx, x, W, H, 1, C,
                                                             x->nb[1], x->nb[2], x->nb[3], 0));
    struct ggml_tensor * last  = ggml_cont(ctx, ggml_view_4d(ctx, x, W, H, 1, C,
                                                             x->nb[1], x->nb[2], x->nb[3],
                                                             (size_t) (T - 1) * x->nb[2]));

    struct ggml_tensor * out = x;
    for (int i = 0; i < left;  i++) { out = ggml_concat(ctx, first, out, 2); }
    for (int i = 0; i < right; i++) { out = ggml_concat(ctx, out, last,  2); }
    return out;
}

// Measured per-dispatch cost of the widest LTX-2.5 decoder conv, in ms per MiB
// of im2col, on the SLOWEST fleet host under sustained load. Measured on
// `.44.168` (126.7 ms at a 256 MiB budget = 0.495 ms/MiB) and derated by the
// documented 1.59x fleet spread: 1.35x host (§40.4) x 1.18x sustained (§36).
// Used to convert a per-dispatch time target into a chunk size in bytes.
static constexpr double LTX2_VAE_CONV_MS_PER_MIB_SLOWEST = 0.787;

// The shipped chunk ceiling: a 400 ms per-dispatch target (the ~2.0 s amdgpu
// compute-ring timeout with a 5x margin) at the rate above is 508 MiB, rounded
// down to a power of two. See the derivation in the function body.
static constexpr size_t LTX2_VAE_CONV_DISPATCH_CHUNK_BYTES = 256ull * 1024 * 1024;

// Accessor for the constant itself, so the duplication guard in test-vae can
// compare the two stacks' caps DIRECTLY on any machine. The backend-derived
// budget paths degenerate to 0/SIZE_MAX off Vulkan, which let the old guard
// pass while a cap drifted (review r3 medium finding).
size_t ltx2_vae_conv3d_dispatch_cap_bytes(void) {
    return LTX2_VAE_CONV_DISPATCH_CHUNK_BYTES;
}

size_t ltx2_vae_device_im2col_budget(ggml_backend_t backend) {
    return ltx2_vae_device_im2col_budget_for_buft(
        backend ? ggml_backend_get_default_buffer_type(backend) : nullptr);
}

size_t ltx2_vae_device_im2col_budget_for_buft(ggml_backend_buffer_type_t buft) {
    const char * e = getenv("LLAMA_LTX2_VAE_CONV_CHUNK_MB");
    if (e && e[0]) {
        const unsigned long long mb = strtoull(e, nullptr, 10);
        return mb == 0 ? 0 : (size_t) mb * 1024ull * 1024ull;
    }
    if (!buft) { return 0; }   // the CPU path: one allocation, no ceiling
    // Whatever the buffer type declares. ggml's default for a backend that
    // declares nothing is SIZE_MAX, so CUDA emits each conv whole and pays
    // nothing for a limit it does not have -- which is measured: chunking the
    // CUDA decode unconditionally cost it 0.72 s -> 0.85 s.
    const size_t m = ggml_backend_buft_get_max_size(buft);

    // ---- the TIME ceiling, and why a memory ceiling alone corrupts renders ---
    //
    // A memory-only budget sizes a chunk by what the device can ALLOCATE, which
    // on RADV GFX1151 is maxBufferSize = 4 GiB. One 4 GiB im2col chunk is one
    // mul_mat dispatch, and on `.44.168` that dispatch takes ~2.0 s (measured:
    // the widest decoder conv runs 126.7 ms at a 256 MiB budget, and the 4 GiB
    // chunk is ~15.4x that). The amdgpu compute ring gives up at ~2 s -- the
    // observed reset interval is exactly 2.0 s -- so the dispatch is killed:
    //
    //   amdgpu: ring comp_1.3.0 timeout, signaled seq=N, emitted seq=N+2
    //   amdgpu: Ring comp_1.3.0 reset succeeded
    //   [drm] device wedged, but recovered through reset
    //
    // "recovered" means the FENCE IS FORCE-SIGNALLED. ggml sees a successful
    // submission, the decode "completes", the server returns HTTP 200 -- and the
    // dispatch's output buffer holds whatever was in it when the queue died.
    // That is the silent corruption: a production render returns pure noise with
    // a correct stage table. Measured on `.44.168`: at the 4 GiB default the
    // decode wedged with 15 ring resets and never returned; at 256 MiB the same
    // latent decoded in 14.0 s with ZERO resets -- and 2.1x FASTER than the
    // default, because the killed dispatches were being retried.
    //
    // So the chunk has to be bounded by TIME. The bound is derived, not picked:
    //
    //   ring timeout                  ~2.0 s   (measured, reset interval)
    //   target margin                 5x       => 400 ms per dispatch
    //   rate on `.44.168`             126.7 ms / 256 MiB = 0.495 ms/MiB (measured)
    //   slowest fleet host under load 1.35x host (§40.4) x 1.18x sustained (§36)
    //                                 = 1.59x  => 0.787 ms/MiB
    //   budget                        400 ms / 0.787 ms/MiB = 508 MiB
    //   rounded DOWN to a power of two               => 256 MiB
    //
    // 256 MiB is the value actually verified with zero resets, and it leaves the
    // slowest host under load at ~202 ms -- a 10x margin under the timeout.
    //
    // CUDA is untouched. Its buffer type declares SIZE_MAX, which is the marker
    // for "this device publishes no allocation limit"; those backends keep the
    // uncapped whole-conv path and the 0.72 s decode measured above. The time
    // ceiling applies only where the device declares a real ceiling, which is
    // exactly the Vulkan/amdgpu case this defect lives in.
    if (m == SIZE_MAX) { return m; }

    size_t cap = LTX2_VAE_CONV_DISPATCH_CHUNK_BYTES;
    if (const char * ms = getenv("LLAMA_LTX2_VAE_CONV_DISPATCH_MS")) {
        // Re-derive the cap from a caller-supplied per-dispatch time target,
        // using the same measured 0.787 ms/MiB slowest-host-under-load rate.
        const double want_ms = atof(ms);
        if (want_ms > 0.0) {
            const double mib = want_ms / LTX2_VAE_CONV_MS_PER_MIB_SLOWEST;
            cap = mib < 1.0 ? (size_t) (1ull << 20) : (size_t) (mib * 1024.0 * 1024.0);
        }
    }
    return std::min(m, cap);
}

struct ggml_tensor * ltx2_vae_conv3d(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w, struct ggml_tensor * b, int IC, int causal,
    size_t im2col_budget
) {
    if (!x || !w) { return nullptr; }
    // w is the GGUF 4-D fold of PyTorch [OC, IC, kD, kH, kW]: ne = [kW,kH,kD,IC*OC].
    const int64_t KW = w->ne[0], KH = w->ne[1], KD = w->ne[2];

    const int left  = causal ? (int) (KD - 1) : (int) ((KD - 1) / 2);
    const int right = causal ? 0              : (int) ((KD - 1) / 2);
    x = ltx2_vae_pad_time_replicate(ctx, x, left, right);

    // Spatial padding is `zeros` per the config's spatial_padding_mode.
    if (KW > 1 || KH > 1) {
        x = ggml_pad_ext(ctx, x, (int) (KW / 2), (int) (KW / 2),
                                 (int) (KH / 2), (int) (KH / 2), 0, 0, 0, 0);
    }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }

    // ---- the conv, in bounded pieces along the output time axis --------------
    //
    // ggml_conv_3d is im2col_3d + mul_mat, and the im2col is
    // OW*OH*OD rows of IC*KD*KH*KW floats. At 768x512 the widest decoder conv
    // materialises 3456 * 192*128*25 * 4 B = 7.90 GiB in ONE tensor, and the
    // next 4.11 GiB.
    //
    // ggml-vulkan's supports_op rejects any op with a source or destination
    // larger than the device's max_buffer_size BEFORE it looks at the op at all,
    // so those convs were refused on size -- measured, 18 of 42 IM2COL_3D and
    // their 18 MUL_MATs -- and joined the BF16 casts in dragging the graph onto
    // the CPU.
    //
    // Splitting the OUTPUT time axis is exact rather than approximate: with unit
    // stride and no internal padding (both paddings are already materialised in
    // `x` above), output frame `d` depends only on input frames [d, d+KD), so a
    // chunk covering outputs [d0, d0+dn) needs inputs [d0, d0+dn+KD-1) and every
    // output element is computed from exactly the same inputs as before. There is
    // no seam and no blend. It also caps peak activation memory, which is the
    // other half of why a 121-frame decode allocated 46.7 GiB.
    const int64_t OW = x->ne[0] - (KW - 1);
    const int64_t OH = x->ne[1] - (KH - 1);
    const int64_t OD = x->ne[2] - (KD - 1);
    const int64_t row = (int64_t) IC * KD * KH * KW;   // one im2col row

    // The budget arrives denominated in BYTES of im2col, but what the ring
    // timeout actually bounds is dispatch TIME, and that scales with im2col
    // ELEMENTS (rows x k), not bytes. A narrower weight type halves the bytes
    // per row, so an unscaled byte budget silently buys twice the rows and
    // twice the GEMM -- measured: with LLAMA_LTX2_VAE_F16=1 the same
    // 256 MiB cap produced chunks holding 2x the frames. Scale the budget by
    // the weight's own size so a chunk is a fixed amount of WORK regardless of
    // precision, which is what the 400 ms derivation assumed.
    //
    // Normalised against F32, the type the cap was measured on, so the shipped
    // F32 path is bit-for-bit unchanged (factor exactly 1).
    size_t budget = im2col_budget;
    if (budget > 0 && budget != SIZE_MAX) {
        const size_t ts = ggml_type_size(w->type);
        if (ts > 0 && ts != sizeof(float)) {
            budget = (size_t) ((double) budget * (double) ts / (double) sizeof(float));
            if (budget == 0) { budget = 1; }
        }
    }
    const size_t per_frame = (size_t) OW * OH * (size_t) row * ggml_type_size(w->type);

    int64_t chunk = OD;
    if (budget > 0 && per_frame > 0 && OD > 0) {
        chunk = (int64_t) (budget / per_frame);
        if (chunk < 1)  { chunk = 1; }
        if (chunk > OD) { chunk = OD; }
    }

    if (chunk >= OD) {
        x = vae_conv_3d_f32acc(ctx, w, x, IC);
    } else {
        struct ggml_tensor * acc = nullptr;
        for (int64_t d0 = 0; d0 < OD; d0 += chunk) {
            const int64_t dn = std::min(chunk, OD - d0);
            const int64_t tn = dn + KD - 1;
            struct ggml_tensor * s =
                ggml_cont(ctx, ggml_view_4d(ctx, x, x->ne[0], x->ne[1], tn, x->ne[3],
                                            x->nb[1], x->nb[2], x->nb[3],
                                            (size_t) d0 * x->nb[2]));
            struct ggml_tensor * p = vae_conv_3d_f32acc(ctx, w, s, IC);
            if (!p) { return nullptr; }
            acc = acc ? ggml_concat(ctx, acc, p, 2) : p;
        }
        x = acc;
    }
    if (!x) { return nullptr; }

    if (b) {
        struct ggml_tensor * bb = ggml_reshape_4d(ctx, b, 1, 1, 1, ggml_nelements(b));
        x = ggml_add(ctx, x, bb);
    }
    return x;
}

// pixel_norm: x / sqrt(mean_c(x^2) + eps), no learnable scale. Permute the
// channel axis to ne[0] because that is the axis ggml_rms_norm reduces.
static struct ggml_tensor * ltx2_vae_pixel_norm(
    struct ggml_context * ctx, struct ggml_tensor * x, float eps
) {
    struct ggml_tensor * p = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 3, 0));  // [C,W,H,T]
    p = ggml_rms_norm(ctx, p, eps);
    return ggml_cont(ctx, ggml_permute(ctx, p, 3, 0, 1, 2));                    // [W,H,T,C]
}

struct ggml_tensor * ltx2_vae_depth_to_space(
    struct ggml_context * ctx, struct ggml_tensor * x, int st, int sh, int sw
) {
    if (!x) { return nullptr; }
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];
    const int64_t f = (int64_t) st * sh * sw;
    if (f <= 0 || C % f != 0) {
        fprintf(stderr, "ltx2_vae_depth_to_space: %lld channels is not divisible by "
                        "st*sh*sw = %lld\n", (long long) C, (long long) f);
        return nullptr;
    }
    const int64_t Cout = C / f;
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }

    // Memory order of x, fastest to slowest: w, h, t, iw, ih, it, c -- because
    // the packed channel index is ((c*st + it)*sh + ih)*sw + iw.
    // Target order:                 iw, w, ih, h, it, t, c.
    // Three passes, each hoisting one sub-index in front of its axis.

    // (1) width: [W, H*T, sw, sh*st*Cout] -> [sw, W, H*T, ...] -> [sw*W, H, T, ...]
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, W, H * T, sw, sh * st * Cout);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
    y = ggml_reshape_4d(ctx, y, sw * W, H * T, sh, st * Cout);

    // (2) height: [W', H*T, sh, st*Cout] -> [W', sh, H*T, ...] -> [W', sh*H, T, ...]
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    y = ggml_reshape_4d(ctx, y, sw * W * sh * H, T, st, Cout);

    // (3) time: [W'*H', T, st, Cout] -> [W'*H', st, T, Cout]
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    y = ggml_reshape_4d(ctx, y, sw * W, sh * H, st * T, Cout);

    // The causal trim: the first (st - 1) output frames are dropped, which is
    // what turns T latent frames into 8*(T-1)+1 video frames overall.
    if (st > 1) {
        y = ggml_cont(ctx, ggml_view_4d(ctx, y, y->ne[0], y->ne[1], y->ne[2] - (st - 1), y->ne[3],
                                        y->nb[1], y->nb[2], y->nb[3],
                                        (size_t) (st - 1) * y->nb[2]));
    }
    return y;
}

// The EXACT MIRROR of ltx2_vae_depth_to_space, written as its mirror on purpose
// so the two can be diffed line for line.
//
//   in  [W*sw, H*sh, T*st, Cout]
//   out [W,    H,    T,    Cout*st*sh*sw]
//   out[w, h, t, ((c*st + it)*sh + ih)*sw + iw] = in[w*sw+iw, h*sh+ih, t*st+it, c]
//
// THERE IS NO CAUSAL TRIM HERE, and that asymmetry with depth_to_space is
// deliberate. depth_to_space drops its first (st-1) output frames; the encoder's
// downsampler instead PRE-PADS its input by (st-1) frames before calling this
// (see vae_downsample_3d), which is what the reference does and what makes the
// two halves compose. Putting a trim here as well would silently shorten every
// downsample.
struct ggml_tensor * ltx2_vae_space_to_depth(
    struct ggml_context * ctx, struct ggml_tensor * x, int st, int sh, int sw
) {
    if (!x) { return nullptr; }
    if (st < 1 || sh < 1 || sw < 1) {
        fprintf(stderr, "ltx2_vae_space_to_depth: strides must be >= 1; got (%d,%d,%d)\n",
                st, sh, sw);
        return nullptr;
    }
    const int64_t Wi = x->ne[0], Hi = x->ne[1], Ti = x->ne[2], C = x->ne[3];
    if (Wi % sw != 0 || Hi % sh != 0 || Ti % st != 0) {
        fprintf(stderr, "ltx2_vae_space_to_depth: [%lld,%lld,%lld] is not divisible by "
                        "(sw,sh,st) = (%d,%d,%d)\n",
                (long long) Wi, (long long) Hi, (long long) Ti, sw, sh, st);
        return nullptr;
    }
    const int64_t W = Wi / sw, H = Hi / sh, T = Ti / st;
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }

    // Memory order of x, fastest to slowest: iw, w, ih, h, it, t, c.
    // Target order:                          w, h, t, iw, ih, it, c,
    // because the packed channel index ((c*st + it)*sh + ih)*sw + iw has `iw`
    // varying fastest and `it` slowest.
    //
    // Three passes, each hoisting one sub-index OUT from in front of its axis.
    // THE ORDER OF THE THREE PASSES IS TIME, HEIGHT, WIDTH -- the reverse of
    // depth_to_space's width, height, time -- and that is not cosmetic. Each
    // hoist lands its sub-index FASTER than every sub-index hoisted before it,
    // so hoisting width first would leave `iw` the SLOWEST of the three and pack
    // the channel as ((c*sw + iw)*sh + ih)*st + it. That produces a tensor of
    // exactly the right shape holding exactly the right multiset of numbers in
    // the wrong places: measured, corr 0.68 against the reference with an
    // identical RMS, which is the documented ggml permute-order bug pattern and
    // is precisely what the first version of this function did.

    // (1) time: [Wi*Hi, st, T, C] -> [Wi*Hi, T, st, C]
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, Wi * Hi, st, T, C);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));

    // (2) height: [Wi, sh, H*T, st*C] -> [Wi, H*T, sh, st*C]
    y = ggml_reshape_4d(ctx, y, Wi, sh, H * T, (int64_t) st * C);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));

    // (3) width: [sw, W, H*T, sh*st*C] -> [W, H*T, sw, sh*st*C]
    y = ggml_reshape_4d(ctx, y, sw, W, H * T, (int64_t) sh * st * C);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));

    return ggml_reshape_4d(ctx, y, W, H, T, (int64_t) st * sh * sw * C);
}

// The EXACT MIRROR of ltx2_vae_unpatchify: the encoder's input patchify.
//
//   in  [W*p, H*p, T, C]
//   out [W,   H,   T, C*p*p]
//   out[w, h, t, (c*p + a)*p + b] = in[w*p + a, h*p + b, t, c]
//
// THAT THIS IS THE INVERSE OF unpatchify IS A DERIVED FACT, NOT AN ASSUMPTION,
// and it is worth writing down because the two reference permutations LOOK
// different: the encoder's is `(0,1,3,7,5,2,4,6)` and the decoder's is
// `(0,1,5,2,6,4,7,3)`. Working the encoder's out with p_t = 1 gives a packed
// channel index of ((c*p_t + it)*p + iw)*p + ih = (c*p + a)*p + b with `a` the
// WIDTH sub-index and `b` the HEIGHT one -- which is verbatim what
// ltx2_vae_unpatchify's comment says it consumes. test_vae_patchify pins this
// both by the element-wise formula and by composing the two.
struct ggml_tensor * ltx2_vae_patchify(
    struct ggml_context * ctx, struct ggml_tensor * x, int p, int p_t
) {
    if (!x) { return nullptr; }
    if (p_t != 1) {
        fprintf(stderr, "ltx2_vae_patchify: patch_size_t=%d; only 1 is implemented "
                        "(this checkpoint's config says 1)\n", p_t);
        return nullptr;
    }
    if (p < 1) {
        fprintf(stderr, "ltx2_vae_patchify: patch_size must be >= 1; got %d\n", p);
        return nullptr;
    }
    const int64_t Wf = x->ne[0], Hf = x->ne[1], T = x->ne[2], C = x->ne[3];
    if (Wf % p != 0 || Hf % p != 0) {
        fprintf(stderr, "ltx2_vae_patchify: %lldx%lld is not divisible by patch_size %d\n",
                (long long) Wf, (long long) Hf, p);
        return nullptr;
    }
    const int64_t W = Wf / p, H = Hf / p;
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }

    // Memory order in, fastest to slowest: a, w, b, h, t, c.
    // Target:                              w, h, t, b, a, c.

    // (1) hoist a out from in front of w: [p, W, Hf, T*C] -> [W, Hf, p, T*C]
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, p, W, Hf, T * C);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));

    // (2) hoist b out from in front of h: [W, p, H, p*T*C] -> [W, H, p, p*T*C]
    y = ggml_reshape_4d(ctx, y, W, p, H, (int64_t) p * T * C);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));

    // (3) the sub-indices are now (b, a) sitting between the spatial axes and t;
    // slide t in front of them: [W*H, p*p, T, C] -> [W*H, T, p*p, C]
    y = ggml_reshape_4d(ctx, y, W * H, (int64_t) p * p, T, C);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));

    return ggml_reshape_4d(ctx, y, W, H, T, C * p * p);
}

// The downsampler's residual: mean over CONSECUTIVE runs of `g` packed channels.
// `x` is [W, H, T, G*g] and the result is [W, H, T, G]. The reference is
// `unflatten(1, (-1, group_size)).mean(dim=2)`, i.e. packed channel `cp` maps to
// output `cp / g` -- consecutive, not strided.
static struct ggml_tensor * vae_group_mean(struct ggml_context * ctx,
                                           struct ggml_tensor * x, int64_t g) {
    if (!x || g < 1) { return nullptr; }
    if (g == 1) { return x; }
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];
    if (C % g != 0) {
        fprintf(stderr, "vae_group_mean: %lld channels is not divisible by the group size %lld\n",
                (long long) C, (long long) g);
        return nullptr;
    }
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
    // ggml_mean reduces ne[0], so the group index has to be brought there.
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, W * H * T, g, C / g, 1);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));   // [g, W*H*T, C/g, 1]
    y = ggml_mean(ctx, y);                                  // [1, W*H*T, C/g, 1]
    return ggml_reshape_4d(ctx, y, W, H, T, C / g);
}

struct ggml_tensor * ltx2_vae_unpatchify(
    struct ggml_context * ctx, struct ggml_tensor * x, int p, int p_t
) {
    if (!x) { return nullptr; }
    if (p_t != 1) {
        fprintf(stderr, "ltx2_vae_unpatchify: patch_size_t=%d; only 1 is implemented "
                        "(this checkpoint's config says 1)\n", p_t);
        return nullptr;
    }
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];
    const int64_t f = (int64_t) p * p;
    if (f <= 0 || C % f != 0) {
        fprintf(stderr, "ltx2_vae_unpatchify: %lld channels is not divisible by p*p = %lld\n",
                (long long) C, (long long) f);
        return nullptr;
    }
    const int64_t Cout = C / f;
    if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }

    // Channel index is c*p*p + a*p + b, and the reference permutation sends
    // `a` to the WIDTH axis and `b` to the HEIGHT axis:
    //   out[x = w*p + a, y = h*p + b, t, c] = in[w, h, t, c*p*p + a*p + b]
    // Memory order in : w, h, t, b, a, c.  Target: a, w, b, h, t, c.

    // (1) hoist a in front of w
    struct ggml_tensor * y = ggml_reshape_4d(ctx, x, W * H * T * p, p, Cout, 1);
    y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));
    y = ggml_reshape_4d(ctx, y, p * W, H * T, p, Cout);

    // (2) hoist b in front of h
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
    y = ggml_reshape_4d(ctx, y, p * W, p * H, T, Cout);
    return y;
}

// ---------------------------------------------------------------------------
// Weights + load
// ---------------------------------------------------------------------------

namespace {

struct vae_conv {
    struct ggml_tensor * w = nullptr;
    struct ggml_tensor * b = nullptr;
    int64_t ic = 0, oc = 0;
};

struct vae_resblock {
    vae_conv c1, c2;
};

// One entry of the flat `decoder.up_blocks.N` list: either a run of res blocks
// or a single upsample conv.
struct vae_stage {
    bool is_up = false;
    std::vector<vae_resblock> res;
    vae_conv conv;
    int st = 1, sh = 1, sw = 1;
};

// One entry of the flat `encoder.down_blocks.N` list. Structurally the mirror of
// vae_stage: either a run of res blocks or a single DOWNsample, which is a
// stride-1 conv plus a space-to-depth plus a grouped-mean residual.
struct vae_enc_stage {
    bool is_down = false;
    std::vector<vae_resblock> res;
    vae_conv conv;
    int st = 1, sh = 1, sw = 1;
    int64_t group_size = 1;   // (in_channels * st*sh*sw) / out_channels
};

struct vae_source {
    std::unordered_map<std::string, struct ggml_tensor *> byname;
    std::set<std::string> used;
    std::string first_error;

    void fail(const std::string & m) { if (first_error.empty()) { first_error = m; } }

    struct ggml_tensor * find(const std::string & n) {
        auto it = byname.find(n);
        return it == byname.end() ? nullptr : it->second;
    }

    // A conv3d weight/bias pair. `ic`/`oc` are checked against the folded
    // ne[3] = IC*OC, which is the only thing that distinguishes, say, a
    // 512->512 conv from a 256->1024 one.
    bool conv(vae_conv & out, const std::string & p, int64_t ic, int64_t oc, int64_t k) {
        const std::string wn = p + ".conv.weight";
        const std::string bn = p + ".conv.bias";
        struct ggml_tensor * w = find(wn);
        struct ggml_tensor * b = find(bn);
        if (!w) { fail("missing tensor \"" + wn + "\""); return false; }
        if (!b) { fail("missing tensor \"" + bn + "\""); return false; }
        used.insert(wn);
        used.insert(bn);
        char buf[512];
        if (w->ne[0] != k || w->ne[1] != k || w->ne[2] != k || w->ne[3] != ic * oc) {
            snprintf(buf, sizeof(buf),
                     "tensor \"%s\" has shape [%lld,%lld,%lld,%lld], expected [%lld,%lld,%lld,%lld] "
                     "(a %lld->%lld conv3d folded to 4-D)",
                     wn.c_str(), (long long) w->ne[0], (long long) w->ne[1],
                     (long long) w->ne[2], (long long) w->ne[3],
                     (long long) k, (long long) k, (long long) k, (long long) (ic * oc),
                     (long long) ic, (long long) oc);
            fail(buf);
            return false;
        }
        if (ggml_nelements(b) != oc) {
            snprintf(buf, sizeof(buf), "tensor \"%s\" has %lld elements, expected %lld",
                     bn.c_str(), (long long) ggml_nelements(b), (long long) oc);
            fail(buf);
            return false;
        }
        out.w = w; out.b = b; out.ic = ic; out.oc = oc;
        return true;
    }
};

}  // namespace

struct ltx2_vae {
    struct ggml_context * ctx_w = nullptr;
    struct gguf_context * gguf  = nullptr;

    struct ltx2_vae_config cfg = {};

    int n_tensors      = 0;
    int n_tensors_used = 0;
    int n_threads      = 4;
    int latent_space   = LTX2_LATENT_UNSET;   // no default: see the header
    int fps            = 0;                   // ditto

    // Temporal tiling of the decode, in SAMPLE frames. See the header: this is
    // diffusers' `_temporal_tiled_decode` with its own (16, 8) replaced by a
    // tile this codebase has verified, and it engages only ABOVE that size.
    bool tile_t          = true;
    int  tile_t_min      = 32;
    int  tile_t_stride   = 24;
    int  tile_t_engage   = 32;    // sample frames; tile only ABOVE this (== one tile)

    vae_conv conv_in, conv_out;
    std::vector<vae_stage> stages;

    // ---- the encoder ------------------------------------------------------
    // CLAIMED EAGERLY, WIDENED LAZILY, and the split is the point.
    //
    // gguf_init_from_file already materialises all 170 tensors' BF16 bytes, so
    // the encoder's 638 MB is resident whether or not anything walks it; what a
    // t2v-only server can genuinely avoid is the F32 COPY, which is the 1.28 GB
    // the img2vid design spec §2 costs out. So the name walk, the shape checks
    // and the tensor accounting all run at load -- which is what lets the
    // "nothing unaccounted for" bite below be `used == total` with no exemption
    // list -- and only ltx2_vae_encoder_prepare, called on the first encode,
    // spends the memory.
    vae_conv enc_conv_in, enc_conv_out;
    std::vector<vae_enc_stage> enc_stages;
    struct ggml_context * ctx_enc_f32 = nullptr;
    bool enc_widened = false;

    // F32 copies of every DECODER conv weight and bias, widened once at load.
    // See vae_widen_to: the graph used to do this per weight per graph with
    // ggml_cast, and BF16->F32 is an op ggml-vulkan refuses. This context, not
    // ctx_w, is what gets migrated onto the device.
    //
    // The encoder's widened copies live in ctx_enc_f32 and are made only on the
    // first encode, so a t2v-only server never allocates them and this context
    // -- the one that is uploaded to the device -- holds decoder weights only,
    // exactly as it did before the encoder existed.
    struct ggml_context * ctx_f32 = nullptr;

    // HOST FALLBACK for the decode. Once ctx_f32 has been migrated to a device
    // there is no host copy of the decoder weights, so an accelerated decode
    // that cannot allocate its slab (cudaMalloc out of memory at decode time,
    // after a successful denoise, 2026-09-14 on the CUDA host) used to fail the
    // whole render. On first need the BF16 originals in ctx_w are widened
    // again into ctx_f32_host and the same slab graph runs on the CPU.
    struct ggml_context * ctx_f32_host = nullptr;
    vae_conv               conv_in_h, conv_out_h;
    std::vector<vae_stage> stages_h;
    bool                   host_fallback_ready = false;
    int                    host_fallback_runs  = 0;

    std::vector<float> latent_mean, latent_std;

    // Accelerator state for the decode. Prepared lazily on the first slab and
    // kept for the VAE's lifetime so the conv weights upload once, not once per
    // temporal tile.
    struct ltx2_gpu_state gpu;

    // ADMISSION BOOKKEEPING for ltx2_vae_decode_slab_bytes. The estimate builds
    // the real slab graph and asks ggml's allocator what it would need, which
    // is exact but not free (a 16k-node build), and the server's frame
    // enumeration asks it for every 1+8k count up to 2881 -- so the answer is
    // cached by the only inputs it depends on. `last_slab_bytes` is what the
    // CPU decode path actually allocated for its most recent slab, kept so a
    // test can hold the estimate to the measurement.
    std::map<std::tuple<int64_t, int64_t, int64_t, size_t>, size_t> slab_bytes_cache;
    size_t last_slab_bytes = 0;
};

const struct ltx2_vae_config * ltx2_vae_config_of(const struct ltx2_vae * v) { return v ? &v->cfg : nullptr; }
int  ltx2_vae_n_tensors     (const struct ltx2_vae * v) { return v ? v->n_tensors      : 0; }
int  ltx2_vae_n_tensors_used(const struct ltx2_vae * v) { return v ? v->n_tensors_used : 0; }
void ltx2_vae_set_n_threads (struct ltx2_vae * v, int n) { if (v && n > 0) { v->n_threads = n; } }
const float * ltx2_vae_latent_mean(const struct ltx2_vae * v) { return v ? v->latent_mean.data() : nullptr; }
const float * ltx2_vae_latent_std (const struct ltx2_vae * v) { return v ? v->latent_std.data()  : nullptr; }

bool ltx2_vae_set_latent_space(struct ltx2_vae * v, int space) {
    if (!v || (space != LTX2_LATENT_NORMALIZED && space != LTX2_LATENT_DENORMALIZED)) {
        return false;
    }
    v->latent_space = space;
    return true;
}
int ltx2_vae_latent_space_of(const struct ltx2_vae * v) { return v ? v->latent_space : LTX2_LATENT_UNSET; }

bool ltx2_vae_set_fps(struct ltx2_vae * v, int fps) {
    if (!v || fps <= 0) { return false; }
    v->fps = fps;
    return true;
}
int ltx2_vae_fps_of(const struct ltx2_vae * v) { return v ? v->fps : 0; }

// ---- temporal tiling knobs ------------------------------------------------

bool ltx2_vae_set_temporal_tiling(struct ltx2_vae * v, int min_sample, int stride_sample) {
    if (!v) { return false; }
    const int Tc = v->cfg.temporal_compression;
    if (Tc <= 1) {
        fprintf(stderr, "ltx2_vae_set_temporal_tiling: this VAE's temporal_compression is %d; "
                        "there is no latent time axis to tile\n", Tc);
        return false;
    }
    // Both sizes are in SAMPLE frames and are divided by the temporal
    // compression to get the latent-space tile and stride. A size that is not a
    // multiple of it would truncate there, and the truncation is invisible: the
    // decode still runs, just with a stride that is not the one asked for and a
    // cross-fade that no longer lines up with the tile it is fading.
    if (min_sample <= 0 || stride_sample <= 0) {
        fprintf(stderr, "ltx2_vae_set_temporal_tiling: both sizes must be positive; got (%d, %d)\n",
                min_sample, stride_sample);
        return false;
    }
    if (min_sample % Tc != 0 || stride_sample % Tc != 0) {
        fprintf(stderr, "ltx2_vae_set_temporal_tiling: both sizes are in SAMPLE frames and must be "
                        "multiples of this VAE's temporal compression (%d); (%d, %d) is not. The "
                        "loop divides them to get the latent tile and stride, so a remainder would "
                        "silently shorten the stride.\n", Tc, min_sample, stride_sample);
        return false;
    }
    if (stride_sample >= min_sample) {
        fprintf(stderr, "ltx2_vae_set_temporal_tiling: the stride (%d) must be strictly smaller "
                        "than the tile (%d). They are equal or inverted here, which leaves a "
                        "cross-fade width of %d -- tiles would be butt-joined and every boundary "
                        "would be a hard step.\n",
                stride_sample, min_sample, min_sample - stride_sample);
        return false;
    }
    v->tile_t        = true;
    v->tile_t_min    = min_sample;
    v->tile_t_stride = stride_sample;
    return true;
}

void ltx2_vae_disable_temporal_tiling(struct ltx2_vae * v) { if (v) { v->tile_t = false; } }
bool ltx2_vae_temporal_tiling_enabled(const struct ltx2_vae * v) { return v && v->tile_t; }
int  ltx2_vae_temporal_tile_min   (const struct ltx2_vae * v) { return v ? v->tile_t_min    : 0; }
int  ltx2_vae_temporal_tile_stride(const struct ltx2_vae * v) { return v ? v->tile_t_stride : 0; }
int  ltx2_vae_temporal_tile_blend (const struct ltx2_vae * v) {
    return v ? v->tile_t_min - v->tile_t_stride : 0;
}

bool ltx2_vae_set_temporal_tiling_threshold(struct ltx2_vae * v, int engage_above_sample_frames) {
    if (!v) { return false; }
    const int Tc = v->cfg.temporal_compression;
    if (Tc <= 1 || engage_above_sample_frames < 1) {
        fprintf(stderr, "ltx2_vae_set_temporal_tiling_threshold: %d is not a usable threshold\n",
                engage_above_sample_frames);
        return false;
    }
    v->tile_t_engage = engage_above_sample_frames;
    return true;
}

int ltx2_vae_temporal_tiling_threshold(const struct ltx2_vae * v) {
    return v ? v->tile_t_engage : 0;
}

bool ltx2_vae_would_tile(const struct ltx2_vae * v, int64_t latent_frames) {
    if (!v || !v->tile_t) { return false; }
    const int Tc = v->cfg.temporal_compression;
    if (Tc <= 1) { return false; }
    // THE THRESHOLD IS SEPARATE FROM THE TILE SIZE, and that is a deliberate
    // departure from the reference, which uses one number for both
    // (`num_frames > tile_latent_min_num_frames`).
    //
    // Measured on this box: decoding 129 frames at 768x512 in one graph
    // allocates 48.5 GiB; memory is roughly 0.38 GiB per output frame, so the
    // tile has to be SMALL -- 32 sample frames is ~12 GiB -- for "bounded" to
    // mean anything.
    //
    // HISTORY: the engage default was 121, to keep that clip on the exact
    // untiled graph it was first verified on. That rationale died twice: the
    // tiled decode was later fixed to shift-0 / mean 0.59/255 against untiled
    // and has carried every 60-120 s render since, and on 2026-08-29 the
    // 45 GiB untiled allocation OOM'd a 96 GB CUDA device under img2vid's
    // extra residency (encoder widen + conditioning state), 500ing a valid
    // request. Tiling now engages above ONE tile on every backend. The
    // decision is deliberately NOT memory-aware: tiled and untiled outputs
    // differ by ~0.6/255, and a render's output must not depend on how much
    // VRAM happened to be free.
    const int64_t engage_lat = (int64_t) (v->tile_t_engage - 1) / Tc + 1;
    return latent_frames > engage_lat;
}

int ltx2_vae_temporal_tile_count(const struct ltx2_vae * v, int64_t latent_frames) {
    if (!ltx2_vae_would_tile(v, latent_frames)) { return 1; }
    // Every tile contributes exactly `stride` output frames (see the emission
    // loop), so this is just how many strides cover the clip -- which is also
    // ceil(latent_frames / stride_lat), the two being the same number because
    // stride = Tc * stride_lat.
    //
    // It was briefly `1 + ceil((n_sample - stride - 1)/stride)` to match a loop
    // whose first tile emitted `stride + 1`. That extra frame was the I1
    // misalignment; with it gone the straightforward count is the right one
    // again.
    //
    // AMENDED with the degenerate-last-tile fix in the emission loop: the loop
    // now stops at the tile whose SUCCESSOR would have fewer than two latent
    // frames, and that last tile emits its whole slab instead of `stride`. So
    // the count is the index of that stopping tile plus one, which is
    // `(latent_frames - 2) / stride_lat + 1` -- one fewer than the strides-that
    // -cover-the-clip number this used to return whenever the clip ended on a
    // one-frame remainder. 181 latent frames at stride 3: 60 tiles, not 61.
    const int64_t Tc         = v->cfg.temporal_compression;
    const int64_t stride_lat = Tc > 0 ? v->tile_t_stride / Tc : 1;
    if (latent_frames < 2 || stride_lat < 1) { return 1; }
    return (int) ((latent_frames - 2) / stride_lat + 1);
}

// Defined with the decode below; the admission estimate above them needs them.
static struct ggml_tensor * vae_build_slab_graph(struct ltx2_vae * v, struct ggml_context * ctx,
                                                 int64_t Wl, int64_t Hl, int64_t Tl,
                                                 size_t im2col_budget,
                                                 struct ggml_tensor ** inp_out,
                                                 const char ** why,
                                                 const vae_conv * conv_in_p,
                                                 const vae_conv * conv_out_p,
                                                 const std::vector<vae_stage> * stages_p);
static size_t vae_slab_graph_nodes(void);
static size_t vae_slab_graph_ctx_bytes(void);

int64_t ltx2_vae_decode_slab_latent_frames(const struct ltx2_vae * v, int64_t latent_frames) {
    if (latent_frames < 1) { return 1; }
    if (!v || !ltx2_vae_would_tile(v, latent_frames)) { return latent_frames; }
    // The tiling loop's tile is `min_lat + 1` latent frames (see the "decoding
    // in N temporal tiles of %lld latent frames" line in ltx2_vae_decode_video).
    const int64_t Tc = v->cfg.temporal_compression;
    return (int64_t) v->tile_t_min / Tc + 1;
}

bool ltx2_vae_decode_would_run_on_device(const struct ltx2_vae * v) {
    if (!v) { return false; }
    if (v->gpu.gpu) { return true; }            // prepared, and on a device
    if (ltx2_gpu_stage_on_cpu("vae")) { return false; }
    return ltx2_pick_device() != nullptr;
}

size_t ltx2_vae_last_decode_slab_bytes(const struct ltx2_vae * v) {
    return v ? v->last_slab_bytes : 0;
}

bool ltx2_vae_decode_slab_bytes(struct ltx2_vae * v, int64_t Wl, int64_t Hl, int64_t Tl,
                                size_t * bytes) {
    if (bytes) { *bytes = 0; }
    if (!v || !bytes || Wl < 1 || Hl < 1 || Tl < 1) { return false; }

    // THE SAME LOWERING THE DECODE WOULD USE. The im2col chunk cap depends on
    // the device the decode will run on, and a graph built for a different cap
    // has different intermediates. If the VAE is already prepared the answer is
    // known; otherwise it is derived the way ltx2_gpu_prepare would derive it,
    // WITHOUT preparing (which would migrate 1.5 GiB of weights as a side
    // effect of a status poll).
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    size_t im2col_budget = ltx2_vae_device_im2col_budget(nullptr);
    if (v->gpu.gpu) {
        buft          = ggml_backend_get_default_buffer_type(v->gpu.gpu);
        im2col_budget = ltx2_vae_device_im2col_budget(v->gpu.gpu);
    } else if (!ltx2_gpu_stage_on_cpu("vae")) {
        if (ggml_backend_dev_t dev = ltx2_pick_device()) {
            ggml_backend_buffer_type_t dbuft = ggml_backend_dev_buffer_type(dev);
            if (dbuft) {
                buft          = dbuft;
                im2col_budget = ltx2_vae_device_im2col_budget_for_buft(dbuft);
            }
        }
    }

    const auto key = std::make_tuple(Wl, Hl, Tl, im2col_budget);
    const auto hit = v->slab_bytes_cache.find(key);
    if (hit != v->slab_bytes_cache.end()) {
        *bytes = hit->second;
        return true;
    }

    const size_t g_mem = vae_slab_graph_ctx_bytes();
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return false; }

    struct ggml_tensor * inp = nullptr;
    const char * why = nullptr;
    struct ggml_tensor * x = vae_build_slab_graph(v, ctx, Wl, Hl, Tl, im2col_budget, &inp, &why, nullptr, nullptr, nullptr);
    if (!x) {
        fprintf(stderr, "ltx2_vae_decode_slab_bytes: %s\n", why ? why : "graph build failed");
        ggml_free(ctx);
        return false;
    }
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, vae_slab_graph_nodes(), false);
    ggml_build_forward_expand(gf, x);

    // ASK, DO NOT ALLOCATE. ggml_gallocr_reserve_n_size runs the allocator's
    // planning pass and reports the buffer it would allocate, without touching
    // host or device memory -- which is the point: this runs on a status poll
    // while a render may hold the device.
    ggml_gallocr_t galloc = ggml_gallocr_new(buft);
    if (!galloc) { ggml_free(ctx); return false; }
    size_t size = 0;
    ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &size);
    ggml_gallocr_free(galloc);
    ggml_free(ctx);

    v->slab_bytes_cache[key] = size;
    *bytes = size;
    return size > 0;
}

int ltx2_vae_missing_preconditions(const struct ltx2_vae * v) {
    if (!v) { return LTX2_VAE_NEEDS_LATENT_SPACE | LTX2_VAE_NEEDS_FPS; }
    int m = 0;
    if (v->latent_space == LTX2_LATENT_UNSET) { m |= LTX2_VAE_NEEDS_LATENT_SPACE; }
    if (v->fps <= 0)                          { m |= LTX2_VAE_NEEDS_FPS; }
    return m;
}

void ltx2_vae_free(struct ltx2_vae * v) {
    if (!v) { return; }
    // The device buffers point into ctx_f32's tensors; free them first.
    ltx2_gpu_free(v->gpu);
    if (v->ctx_f32)     { ggml_free(v->ctx_f32); }
    if (v->ctx_f32_host) { ggml_free(v->ctx_f32_host); }
    if (v->ctx_enc_f32) { ggml_free(v->ctx_enc_f32); }
    if (v->gguf)  { gguf_free(v->gguf); }
    if (v->ctx_w) { ggml_free(v->ctx_w); }
    delete v;
}

static bool vae_kv_u32(struct gguf_context * g, const char * key, int & out) {
    const int64_t k = gguf_find_key(g, key);
    if (k < 0) {
        fprintf(stderr, "ltx2_vae_load: missing KV `%s` -- this loader takes every geometric "
                        "constant from the file and will not invent defaults. Re-run "
                        "convert_ltx2_to_gguf.py --video-vae-conv.\n", key);
        return false;
    }
    out = (int) gguf_get_val_u32(g, k);
    return true;
}

struct ltx2_vae * ltx2_vae_load(const char * path) {
    if (!path || !path[0]) {
        fprintf(stderr, "ltx2_vae_load: no path\n");
        return nullptr;
    }

    struct ltx2_vae * v = new ltx2_vae();
    struct gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &v->ctx_w };
    v->gguf = gguf_init_from_file(path, gp);
    if (!v->gguf) {
        fprintf(stderr, "ltx2_vae_load: cannot open %s\n", path);
        ltx2_vae_free(v);
        return nullptr;
    }

    // ---- which VAE ---------------------------------------------------------
    {
        const int64_t k = gguf_find_key(v->gguf, "ltx2.vae_kind");
        const char * kind = k < 0 ? "" : gguf_get_val_str(v->gguf, k);
        if (strcmp(kind, "video-conv") != 0) {
            fprintf(stderr, "ltx2_vae_load: %s has ltx2.vae_kind=\"%s\", expected \"video-conv\". "
                            "The `video` VAE's decoder is a DIFFUSION decoder (det_stages/diff_blocks, "
                            "attention, timestep conditioning) that needs its own sampler; this loader "
                            "runs the single-pass conv decoder and would silently mis-read it.\n",
                    path, kind);
            ltx2_vae_free(v);
            return nullptr;
        }
    }

    // ---- geometry, all from KV --------------------------------------------
    struct ltx2_vae_config & c = v->cfg;
    bool ok = true;
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.latent_channels",      c.latent_channels);
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.out_channels",         c.out_channels);
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.patch_size",           c.patch_size);
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.patch_size_t",         c.patch_size_t);
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.spatial_compression",  c.spatial_compression);
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.temporal_compression", c.temporal_compression);
    ok = ok && vae_kv_u32(v->gguf, "ltx2.vae.causal_decoder",       c.causal_decoder);
    if (!ok) { ltx2_vae_free(v); return nullptr; }
    {
        const int64_t k = gguf_find_key(v->gguf, "ltx2.vae.norm_eps");
        if (k < 0) {
            fprintf(stderr, "ltx2_vae_load: missing KV `ltx2.vae.norm_eps`\n");
            ltx2_vae_free(v);
            return nullptr;
        }
        c.norm_eps = gguf_get_val_f32(v->gguf, k);
    }

    // THE ENCODER IS CAUSAL AND THE CHECKPOINT DOES NOT SAY SO -- it carries
    // `causal_decoder: false` and no encoder counterpart at all. diffusers'
    // AutoencoderKLLTX2Video defaults `encoder_causal=True`, and
    // LTX2VideoEncoder3d.forward resolves `causal = causal or self.is_causal`,
    // so a call that passes nothing (which is what the img2vid pipeline does)
    // is causal. This is therefore a value read out of the REFERENCE, not out of
    // the file, and it is asserted rather than assumed by the multi-frame arm of
    // test_vae_encode_stages_real: at T = 1 causal and non-causal padding are
    // the same numbers (the kernel fills with copies of the one frame either
    // way), so the single-image img2vid path cannot tell them apart and only a
    // T > 1 parity run can.
    c.causal_encoder = 1;

    // The per-upsample (stride_t, stride_h, stride_w) factorisation. Only the
    // PRODUCT is visible in the channel counts, so this cannot be re-derived
    // here -- it is read from the checkpoint's config by the converter.
    std::vector<int> strides;
    {
        const int64_t k = gguf_find_key(v->gguf, "ltx2.vae.upsample_strides");
        if (k < 0 || gguf_get_arr_type(v->gguf, k) != GGUF_TYPE_INT32 ||
            gguf_get_arr_n(v->gguf, k) == 0 || gguf_get_arr_n(v->gguf, k) % 3 != 0) {
            fprintf(stderr, "ltx2_vae_load: `ltx2.vae.upsample_strides` is missing, not int32, or "
                            "not a multiple of 3. Re-run convert_ltx2_to_gguf.py --video-vae-conv.\n");
            ltx2_vae_free(v);
            return nullptr;
        }
        const int32_t * d = (const int32_t *) gguf_get_arr_data(v->gguf, k);
        strides.assign(d, d + gguf_get_arr_n(v->gguf, k));
    }

    // ---- index every tensor ------------------------------------------------
    vae_source src;
    v->n_tensors = (int) gguf_get_n_tensors(v->gguf);
    for (int i = 0; i < v->n_tensors; i++) {
        const char * n = gguf_get_tensor_name(v->gguf, i);
        src.byname[n] = ggml_get_tensor(v->ctx_w, n);
    }

    auto bail = [&](const std::string & why) {
        fprintf(stderr, "ltx2_vae_load: %s (%s)\n", why.c_str(), path);
        ltx2_vae_free(v);
        return (struct ltx2_vae *) nullptr;
    };

    // ---- walk the flat decoder.up_blocks.N list ----------------------------
    // Which N is a res stage and which is an upsample is read off the file:
    // an upsample carries `up_blocks.N.conv.conv.weight`, a res stage carries
    // `up_blocks.N.res_blocks.M.*`. Channel counts chain forward from conv_in.
    int64_t ch = 1024;  // conv_in's output; checked below against the tensor
    {
        struct ggml_tensor * w = src.find("decoder.conv_in.conv.weight");
        if (!w) { return bail("missing tensor \"decoder.conv_in.conv.weight\""); }
        if (w->ne[3] % c.latent_channels != 0) {
            return bail("decoder.conv_in.conv.weight ne[3] is not a multiple of latent_channels");
        }
        ch = w->ne[3] / c.latent_channels;
        if (!src.conv(v->conv_in, "decoder.conv_in", c.latent_channels, ch, 3)) {
            return bail(src.first_error);
        }
    }

    size_t n_up_seen = 0;
    for (int n = 0; ; n++) {
        const std::string p = "decoder.up_blocks." + std::to_string(n);
        const bool is_up  = src.find(p + ".conv.conv.weight") != nullptr;
        const bool is_res = src.find(p + ".res_blocks.0.conv1.conv.weight") != nullptr;
        if (!is_up && !is_res) { break; }
        if (is_up && is_res) {
            return bail(p + " carries BOTH a `conv` and `res_blocks`; the decoder's flat list "
                            "alternates and this loader cannot tell what it is");
        }

        vae_stage st;
        st.is_up = is_up;
        if (is_up) {
            if (n_up_seen * 3 + 2 >= strides.size()) {
                return bail("more upsample blocks in the file than `ltx2.vae.upsample_strides` "
                            "describes");
            }
            st.st = strides[n_up_seen * 3 + 0];
            st.sh = strides[n_up_seen * 3 + 1];
            st.sw = strides[n_up_seen * 3 + 2];
            n_up_seen++;
            const int64_t f = (int64_t) st.st * st.sh * st.sw;
            struct ggml_tensor * w = src.find(p + ".conv.conv.weight");
            if (w->ne[3] % ch != 0) {
                return bail(p + ".conv.conv.weight ne[3] is not a multiple of its input channels");
            }
            const int64_t oc = w->ne[3] / ch;
            if (oc % f != 0) {
                return bail(p + ".conv.conv.weight emits channels that are not divisible by "
                                "stride_t*stride_h*stride_w");
            }
            if (!src.conv(st.conv, p + ".conv", ch, oc, 3)) { return bail(src.first_error); }
            ch = oc / f;  // depth-to-space consumes the packed factor
        } else {
            for (int m = 0; ; m++) {
                const std::string rp = p + ".res_blocks." + std::to_string(m);
                if (!src.find(rp + ".conv1.conv.weight")) { break; }
                vae_resblock rb;
                // Every res block in this checkpoint is in == out, so there is
                // no shortcut conv and no norm3; a checkpoint that needed one
                // would fail the shape check here rather than skip it silently.
                if (!src.conv(rb.c1, rp + ".conv1", ch, ch, 3)) { return bail(src.first_error); }
                if (!src.conv(rb.c2, rp + ".conv2", ch, ch, 3)) { return bail(src.first_error); }
                st.res.push_back(rb);
            }
            if (st.res.empty()) { return bail(p + " has no res blocks"); }
        }
        v->stages.push_back(st);
    }
    if (v->stages.empty()) { return bail("no decoder.up_blocks.* found"); }
    if (n_up_seen * 3 != strides.size()) {
        return bail("`ltx2.vae.upsample_strides` describes more upsamples than the file has");
    }

    // ---- tail --------------------------------------------------------------
    {
        const int64_t patched = (int64_t) c.out_channels * c.patch_size * c.patch_size * c.patch_size_t;
        if (!src.conv(v->conv_out, "decoder.conv_out", ch, patched, 3)) {
            return bail(src.first_error);
        }
    }

    // ---- per-channel statistics -------------------------------------------
    for (const char * nm : { "per_channel_statistics.mean-of-means",
                             "per_channel_statistics.std-of-means" }) {
        struct ggml_tensor * t = src.find(nm);
        if (!t) { return bail(std::string("missing tensor \"") + nm + "\""); }
        if (ggml_nelements(t) != c.latent_channels) {
            return bail(std::string("tensor \"") + nm + "\" is not [latent_channels]");
        }
        src.used.insert(nm);
        std::vector<float> & dst = strstr(nm, "mean-of-means") ? v->latent_mean : v->latent_std;
        dst.resize(c.latent_channels);
        for (int i = 0; i < c.latent_channels; i++) {
            if (t->type == GGML_TYPE_F32) {
                dst[i] = ((const float *) t->data)[i];
            } else if (t->type == GGML_TYPE_BF16) {
                uint32_t bits = (uint32_t) ((const uint16_t *) t->data)[i] << 16;
                float f; memcpy(&f, &bits, sizeof(f));
                dst[i] = f;
            } else if (t->type == GGML_TYPE_F16) {
                dst[i] = ggml_fp16_to_fp32(((const ggml_fp16_t *) t->data)[i]);
            } else {
                return bail(std::string("tensor \"") + nm + "\" has an unsupported type");
            }
        }
    }

    // ---- walk the flat encoder.down_blocks.N list --------------------------
    //
    // WHERE THE DOWNSAMPLE STRIDES COME FROM, given there is no
    // `ltx2.vae.downsample_strides` KV and adding one would force every fleet
    // host's artifact to be regenerated. They are the ALREADY-SHIPPED
    // `ltx2.vae.upsample_strides`, REVERSED: the checkpoint's `decoder_blocks`
    // is its `encoder_blocks` walked backwards, so the decoder's four upsamples
    // in decoder order -- (2,2,2) (2,2,2) (2,1,1) (1,2,2) -- are the encoder's
    // four downsamples in encoder order read the other way round:
    // (1,2,2) (2,1,1) (2,2,2) (2,2,2). Confirmed against this checkpoint's own
    // `encoder_blocks`: compress_space_res, compress_time_res, compress_all_res,
    // compress_all_res.
    //
    // THAT IS A DERIVATION AND IT IS BITTEN THREE WAYS, because a stride table
    // that is wrong builds a tower which loads, runs, and emits a latent of
    // exactly the right shape (design spec risk 10):
    //
    //   1. the CHANNEL CHAIN. A downsample's conv emits out_channels/(st*sh*sw)
    //      channels, so the stride PRODUCT is what turns the conv's own ne[3]
    //      into the next stage's channel count -- and the next stage's res
    //      blocks are checked at exactly ch x ch. Every wrong product on this
    //      checkpoint lands on a res-block shape mismatch one stage later
    //      (verified by hand for all four).
    //   2. the COMPRESSION TOTALS. patch_size x prod(sw) must equal
    //      spatial_compression and prod(st) must equal temporal_compression,
    //      both read from KV. This pins the factorisation the product cannot.
    //   3. the PER-STAGE REFERENCE DIFF on a NON-SQUARE input
    //      (test_vae_encode_stages_real), which is the only thing that can catch
    //      an h <-> w swap.
    {
        std::vector<int> dstr(strides.rbegin(), strides.rend());
        for (size_t i = 0; i + 2 < dstr.size(); i += 3) { std::swap(dstr[i], dstr[i + 2]); }

        int64_t ech = 0;
        {
            struct ggml_tensor * w = src.find("encoder.conv_in.conv.weight");
            if (!w) { return bail("missing tensor \"encoder.conv_in.conv.weight\""); }
            // conv_in consumes the patchified image: out_channels * patch^2.
            const int64_t ic = (int64_t) c.out_channels * c.patch_size * c.patch_size * c.patch_size_t;
            if (w->ne[3] % ic != 0) {
                return bail("encoder.conv_in.conv.weight ne[3] is not a multiple of "
                            "out_channels*patch_size^2");
            }
            ech = w->ne[3] / ic;
            if (!src.conv(v->enc_conv_in, "encoder.conv_in", ic, ech, 3)) {
                return bail(src.first_error);
            }
        }

        size_t n_down_seen = 0;
        int64_t prod_st = 1, prod_sw = 1, prod_sh = 1;
        for (int n = 0; ; n++) {
            const std::string p = "encoder.down_blocks." + std::to_string(n);
            const bool is_down = src.find(p + ".conv.conv.weight") != nullptr;
            const bool is_res  = src.find(p + ".res_blocks.0.conv1.conv.weight") != nullptr;
            if (!is_down && !is_res) { break; }
            if (is_down && is_res) {
                return bail(p + " carries BOTH a `conv` and `res_blocks`; the encoder's flat list "
                                "alternates and this loader cannot tell what it is");
            }

            vae_enc_stage st;
            st.is_down = is_down;
            if (is_down) {
                if (n_down_seen * 3 + 2 >= dstr.size()) {
                    return bail("more downsample blocks in the file than the reversed "
                                "`ltx2.vae.upsample_strides` describes");
                }
                st.st = dstr[n_down_seen * 3 + 0];
                st.sh = dstr[n_down_seen * 3 + 1];
                st.sw = dstr[n_down_seen * 3 + 2];
                n_down_seen++;
                const int64_t f = (int64_t) st.st * st.sh * st.sw;
                struct ggml_tensor * w = src.find(p + ".conv.conv.weight");
                if (f < 1 || w->ne[3] % ech != 0) {
                    return bail(p + ".conv.conv.weight ne[3] is not a multiple of its input channels");
                }
                const int64_t oc = w->ne[3] / ech;   // what the conv itself emits
                if (!src.conv(st.conv, p + ".conv", ech, oc, 3)) { return bail(src.first_error); }
                // space-to-depth multiplies the channel count back up by f.
                const int64_t out_ch = oc * f;
                if (out_ch % ech != 0) {
                    return bail(p + " emits " + std::to_string(out_ch) + " channels from " +
                                std::to_string(ech) + ", which is not an integer channel multiplier "
                                "-- the stride table and the weight shapes disagree");
                }
                // group_size = (in_channels * st*sh*sw) / out_channels, the
                // reference's own expression. It is what the residual's grouped
                // mean reduces by, and it must divide the packed channel count.
                if ((ech * f) % out_ch != 0) {
                    return bail(p + " has a non-integer downsampler group size");
                }
                st.group_size = (ech * f) / out_ch;
                prod_st *= st.st; prod_sh *= st.sh; prod_sw *= st.sw;
                ech = out_ch;
            } else {
                for (int m = 0; ; m++) {
                    const std::string rp = p + ".res_blocks." + std::to_string(m);
                    if (!src.find(rp + ".conv1.conv.weight")) { break; }
                    vae_resblock rb;
                    if (!src.conv(rb.c1, rp + ".conv1", ech, ech, 3)) { return bail(src.first_error); }
                    if (!src.conv(rb.c2, rp + ".conv2", ech, ech, 3)) { return bail(src.first_error); }
                    st.res.push_back(rb);
                }
                if (st.res.empty()) { return bail(p + " has no res blocks"); }
            }
            v->enc_stages.push_back(st);
        }
        if (v->enc_stages.empty()) { return bail("no encoder.down_blocks.* found"); }
        if (n_down_seen * 3 != dstr.size()) {
            return bail("the reversed `ltx2.vae.upsample_strides` describes more downsamples than "
                        "the encoder has -- the encoder/decoder symmetry this derivation rests on "
                        "does not hold for this checkpoint");
        }

        // BITE 2: the factorisation, not just the product.
        if (prod_sw * c.patch_size != c.spatial_compression ||
            prod_sh * c.patch_size != c.spatial_compression ||
            prod_st != c.temporal_compression) {
            char buf[512];
            snprintf(buf, sizeof(buf),
                     "the encoder's downsample strides multiply out to (t=%lld, h=%lld, w=%lld); with "
                     "patch_size %d that is spatial %lld x %lld and temporal %lld, but this file's KV "
                     "says spatial_compression %d and temporal_compression %d",
                     (long long) prod_st, (long long) prod_sh, (long long) prod_sw, c.patch_size,
                     (long long) (prod_sh * c.patch_size), (long long) (prod_sw * c.patch_size),
                     (long long) prod_st, c.spatial_compression, c.temporal_compression);
            return bail(buf);
        }

        // conv_out emits latent_channels + 1: the 128 means plus ONE shared
        // logvar channel (`latent_log_var: uniform`). Only the means are read on
        // the mode() path -- see ltx2_vae_encode_video -- but the +1 is asserted
        // so a checkpoint that changes this shape fails loudly instead of
        // quietly slicing the wrong 128 channels.
        if (!src.conv(v->enc_conv_out, "encoder.conv_out", ech, c.latent_channels + 1, 3)) {
            return bail(src.first_error);
        }
    }

    // ---- nothing unaccounted for ------------------------------------------
    // EVERY tensor in the file must have been claimed, with no exemption list.
    // This used to read `used + n_encoder == total`, because the 84 `encoder.*`
    // tensors were skipped by name; the encoder walker above claims them, so the
    // check tightens rather than loosens. The easy wrong patch here is to skip
    // `encoder.*` in the encoder walker too and leave the tolerance in place --
    // that would delete the bite, which is why there is no longer a variable to
    // subtract.
    v->n_tensors_used = (int) src.used.size();
    if (v->n_tensors_used != v->n_tensors) {
        for (int i = 0; i < v->n_tensors; i++) {
            const char * n = gguf_get_tensor_name(v->gguf, i);
            if (src.used.count(n) == 0) {
                return bail(std::string("tensor \"") + n + "\" is in the file but was not claimed "
                            "by this loader");
            }
        }
        return bail("the loader claimed a tensor twice: used != total but every name is accounted for");
    }

    // ---- widen every conv weight to F32, once ------------------------------
    {
        std::vector<vae_conv *> convs = { &v->conv_in, &v->conv_out };
        for (vae_stage & st : v->stages) {
            if (st.is_up) { convs.push_back(&st.conv); }
            for (vae_resblock & rb : st.res) { convs.push_back(&rb.c1); convs.push_back(&rb.c2); }
        }

        const enum ggml_type wt = vae_conv_weight_type();

        size_t need = 0;
        int n_widen = 0;
        for (const vae_conv * cv : convs) {
            if (cv->w && cv->w->type != wt) {
                need += (size_t) ggml_nelements(cv->w) * ggml_type_size(wt) + 256;
                n_widen++;
            }
            if (cv->b && cv->b->type != GGML_TYPE_F32) {
                need += (size_t) ggml_nelements(cv->b) * sizeof(float) + 256;
                n_widen++;
            }
        }
        if (n_widen > 0) {
            struct ggml_init_params ip = {
                need + (size_t) convs.size() * 2 * ggml_tensor_overhead() + (1u << 20),
                nullptr, /*.no_alloc =*/ false
            };
            v->ctx_f32 = ggml_init(ip);
            if (!v->ctx_f32) { return bail("could not allocate the widened weight context"); }
            for (vae_conv * cv : convs) {
                if (!vae_widen_to(v->ctx_f32, wt,             cv->w, &cv->w) ||
                    !vae_widen_to(v->ctx_f32, GGML_TYPE_F32,  cv->b, &cv->b)) {
                    return bail("a conv weight is of a type this loader cannot convert");
                }
            }
            fprintf(stderr, "ltx2_vae_load: converted %d conv tensors (weights -> %s, biases -> F32, "
                            "%.2f GiB) so the decode graph contains no cast -- ggml-vulkan refuses "
                            "BF16->F32 and one refused node pulls the whole chain onto the CPU\n",
                    n_widen, ggml_type_name(wt), (double) need / (1024.0 * 1024.0 * 1024.0));
        }
    }
    return v;
}

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

bool ltx2_vae_encoder_ready(const struct ltx2_vae * v) { return v && v->enc_widened; }

bool ltx2_vae_encoder_prepare(struct ltx2_vae * v) {
    if (!v) { return false; }
    if (v->enc_widened) { return true; }
    if (v->enc_stages.empty()) {
        fprintf(stderr, "ltx2_vae_encoder_prepare: this VAE carries no encoder\n");
        return false;
    }

    std::vector<vae_conv *> convs = { &v->enc_conv_in, &v->enc_conv_out };
    for (vae_enc_stage & st : v->enc_stages) {
        if (st.is_down) { convs.push_back(&st.conv); }
        for (vae_resblock & rb : st.res) { convs.push_back(&rb.c1); convs.push_back(&rb.c2); }
    }

    // F32 unconditionally, NOT vae_conv_weight_type(). LLAMA_LTX2_VAE_F16
    // is a decode-throughput knob for a 121-frame conv stack; the encode is one
    // frame with no tiling, so narrowing its weights buys nothing measurable and
    // would put a nine-block tower on the fp16-accumulator exposure that cost
    // the decoder a max |delta| of 36 against a bar of 1.
    const enum ggml_type wt = GGML_TYPE_F32;

    size_t need = 0;
    int n_widen = 0;
    for (const vae_conv * cv : convs) {
        if (cv->w && cv->w->type != wt)              { need += (size_t) ggml_nelements(cv->w) * ggml_type_size(wt) + 256; n_widen++; }
        if (cv->b && cv->b->type != GGML_TYPE_F32)   { need += (size_t) ggml_nelements(cv->b) * sizeof(float) + 256; n_widen++; }
    }
    if (n_widen > 0) {
        struct ggml_init_params ip = {
            need + (size_t) convs.size() * 2 * ggml_tensor_overhead() + (1u << 20),
            nullptr, /*.no_alloc =*/ false
        };
        v->ctx_enc_f32 = ggml_init(ip);
        if (!v->ctx_enc_f32) {
            fprintf(stderr, "ltx2_vae_encoder_prepare: could not allocate the %.2f GiB widened "
                            "encoder weight context\n", (double) need / (1024.0 * 1024.0 * 1024.0));
            return false;
        }
        for (vae_conv * cv : convs) {
            if (!vae_widen_to(v->ctx_enc_f32, wt,            cv->w, &cv->w) ||
                !vae_widen_to(v->ctx_enc_f32, GGML_TYPE_F32, cv->b, &cv->b)) {
                fprintf(stderr, "ltx2_vae_encoder_prepare: an encoder conv weight is of a type "
                                "this loader cannot convert\n");
                ggml_free(v->ctx_enc_f32);
                v->ctx_enc_f32 = nullptr;
                return false;
            }
        }
        fprintf(stderr, "ltx2_vae_encoder_prepare: widened %d encoder conv tensors to F32 "
                        "(%.2f GiB). This is the img2vid-only cost: it is paid on the FIRST "
                        "image-conditioned request and never on a text-only server.\n",
                n_widen, (double) need / (1024.0 * 1024.0 * 1024.0));
    }
    v->enc_widened = true;
    return true;
}

// One downsample stage: pre-pad, conv, space-to-depth, plus the grouped-mean
// residual taken from the SAME pre-padded input. Transliterated from
// LTX2VideoDownsampler3d.forward; the order matters and is preserved.
//
// `sub` is the per-substage tap. The downsampler is the one stage with four
// distinguishable halves and it is where the first parity run diverged, so the
// harness can see inside it rather than only at the block boundary.
static struct ggml_tensor * vae_downsample_3d(
    struct ggml_context * ctx, struct ggml_tensor * x, const vae_enc_stage & st,
    int causal, size_t im2col_budget,
    const std::function<void(const char *, struct ggml_tensor *)> & sub
) {
    if (!x) { return nullptr; }

    // `cat([hs[:, :, :stride_t - 1], hs], dim=2)`: the FIRST (st-1) frames are
    // duplicated in front. At the img2vid T=1 that is (st-1) copies of the only
    // frame, which is also what ltx2_vae_pad_time_replicate(left=st-1) produces
    // -- but the two differ for T > 1 and the reference's is a prefix copy, so
    // it is built explicitly here rather than borrowed.
    if (st.st > 1) {
        if (!ggml_is_contiguous(x)) { x = ggml_cont(ctx, x); }
        struct ggml_tensor * head = ggml_cont(ctx, ggml_view_4d(
            ctx, x, x->ne[0], x->ne[1], st.st - 1, x->ne[3],
            x->nb[1], x->nb[2], x->nb[3], 0));
        x = ggml_concat(ctx, head, x, 2);
    }
    sub("prepad", x);

    struct ggml_tensor * residual = ltx2_vae_space_to_depth(ctx, x, st.st, st.sh, st.sw);
    if (!residual) { return nullptr; }
    sub("res_s2d", residual);
    residual = vae_group_mean(ctx, residual, st.group_size);
    if (!residual) { return nullptr; }
    sub("residual", residual);

    struct ggml_tensor * h =
        ltx2_vae_conv3d(ctx, x, st.conv.w, st.conv.b, (int) st.conv.ic, causal, im2col_budget);
    if (!h) { return nullptr; }
    sub("conv", h);
    h = ltx2_vae_space_to_depth(ctx, h, st.st, st.sh, st.sw);
    if (!h) { return nullptr; }
    sub("conv_s2d", h);
    return ggml_add(ctx, h, residual);
}

// Build the encoder graph over `inp` [W, H, T, out_channels] in [-1, 1].
// `taps`, when non-null, collects one (name, tensor) per stage boundary in the
// same order and under the same names the Python reference dumps them.
static struct ggml_tensor * vae_build_encode(
    struct ltx2_vae * v, struct ggml_context * ctx, struct ggml_tensor * inp,
    size_t im2col_budget,
    std::vector<std::pair<std::string, struct ggml_tensor *>> * taps
) {
    const struct ltx2_vae_config & c = v->cfg;
    const int causal = c.causal_encoder;
    // A TAP MUST BE A REAL NODE, NOT A VIEW. Several stage boundaries here end
    // in ggml_reshape, which is a view whose data aliases its parent; marking one
    // as a graph output does not stop the allocator reusing the parent's buffer,
    // and the readback then returns another stage's numbers. That is not
    // hypothetical -- it is what the first run of this harness did, reporting a
    // broken `patchify` sitting directly above a bit-exact `conv_in`, which is
    // arithmetically impossible and was the tell. Each tap is therefore a
    // separate ggml_cont hung off the side; the main chain is untouched.
    auto tap = [&](const char * n, struct ggml_tensor * t) {
        if (taps && t) { taps->emplace_back(n, ggml_cont(ctx, t)); }
        return t;
    };

    struct ggml_tensor * x = ltx2_vae_patchify(ctx, inp, c.patch_size, c.patch_size_t);
    if (!x) { return nullptr; }
    tap("patchify", x);

    x = ltx2_vae_conv3d(ctx, x, v->enc_conv_in.w, v->enc_conv_in.b, (int) v->enc_conv_in.ic,
                        causal, im2col_budget);
    if (!x) { return nullptr; }
    tap("conv_in", x);

    for (size_t n = 0; n < v->enc_stages.size(); n++) {
        const vae_enc_stage & st = v->enc_stages[n];
        if (st.is_down) {
            const std::string pre = "down_blocks." + std::to_string(n) + ".";
            x = vae_downsample_3d(ctx, x, st, causal, im2col_budget,
                                  [&](const char * nm, struct ggml_tensor * t) {
                                      tap((pre + nm).c_str(), t);
                                  });
            if (!x) { return nullptr; }
        } else {
            for (const vae_resblock & rb : st.res) {
                struct ggml_tensor * h = ltx2_vae_pixel_norm(ctx, x, c.norm_eps);
                h = ggml_silu(ctx, h);
                h = ltx2_vae_conv3d(ctx, h, rb.c1.w, rb.c1.b, (int) rb.c1.ic, causal, im2col_budget);
                if (!h) { return nullptr; }
                h = ltx2_vae_pixel_norm(ctx, h, c.norm_eps);
                h = ggml_silu(ctx, h);
                h = ltx2_vae_conv3d(ctx, h, rb.c2.w, rb.c2.b, (int) rb.c2.ic, causal, im2col_budget);
                if (!h) { return nullptr; }
                x = ggml_add(ctx, h, x);
            }
        }
        tap(("down_blocks." + std::to_string(n)).c_str(), x);
    }

    x = ltx2_vae_pixel_norm(ctx, x, c.norm_eps);
    if (!x) { return nullptr; }
    tap("norm_out", x);
    x = ggml_silu(ctx, x);
    x = ltx2_vae_conv3d(ctx, x, v->enc_conv_out.w, v->enc_conv_out.b, (int) v->enc_conv_out.ic,
                        causal, im2col_budget);
    if (!x) { return nullptr; }
    tap("conv_out", x);

    // ONLY THE FIRST latent_channels ARE THE MEAN, and the rest of the
    // reference's tail is dead code on this path. LTX2VideoEncoder3d.forward
    // ends by repeating its LAST channel 127 times and concatenating, making 256
    // channels that DiagonalGaussianDistribution chunks into 128 mean +
    // 128 logvar. The img2vid pipeline takes `latent_dist.mode()`, which is the
    // mean -- so the repeat, the concat and the whole logvar half are never
    // read. Building them would be graph nodes that provably cannot change the
    // output.
    x = ggml_cont(ctx, ggml_view_4d(ctx, x, x->ne[0], x->ne[1], x->ne[2], c.latent_channels,
                                    x->nb[1], x->nb[2], x->nb[3], 0));
    tap("mean", x);
    return x;
}

bool ltx2_vae_encode_video(struct ltx2_vae * v, const float * rgb,
                           int64_t W, int64_t H, int64_t T,
                           struct ggml_context * out_ctx, struct ggml_tensor ** out) {
    if (!v || !rgb || !out_ctx || !out) {
        fprintf(stderr, "ltx2_vae_encode_video: vae, rgb, out_ctx and out are all required\n");
        return false;
    }
    *out = nullptr;
    const struct ltx2_vae_config & c = v->cfg;

    // Geometry is REFUSED, not rounded. The reference resizes the image to the
    // requested (height, width) before it ever calls encode, so a caller that
    // arrives here with an unencodable size has already lost information
    // somewhere upstream, and silently cropping would hide it.
    if (W < 1 || H < 1 || T < 1) {
        fprintf(stderr, "ltx2_vae_encode_video: degenerate input [%lld,%lld,%lld]\n",
                (long long) W, (long long) H, (long long) T);
        return false;
    }
    if (W % c.spatial_compression != 0 || H % c.spatial_compression != 0) {
        fprintf(stderr, "ltx2_vae_encode_video: %lldx%lld is not a multiple of this VAE's "
                        "spatial_compression (%d). Resize before encoding; this function will not "
                        "crop, because a silent crop changes the framing of the conditioning "
                        "image and nothing downstream could tell.\n",
                (long long) W, (long long) H, c.spatial_compression);
        return false;
    }
    if ((T - 1) % c.temporal_compression != 0) {
        fprintf(stderr, "ltx2_vae_encode_video: %lld frames does not satisfy T = %d*k + 1, which is "
                        "the frame count this VAE's temporal downsamples consume exactly. One frame "
                        "(the img2vid case) always does.\n",
                (long long) T, c.temporal_compression);
        return false;
    }
    if (!ltx2_vae_encoder_prepare(v)) { return false; }

    const size_t n_nodes = 16384;
    const size_t g_mem = n_nodes * (ggml_tensor_overhead() + 128) + ggml_graph_overhead_custom(n_nodes, false);
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        fprintf(stderr, "ltx2_vae_encode_video: could not allocate the graph context\n");
        return false;
    }

    // CPU, deliberately, and this is not the decoder's tiling decision restated.
    // The encode is ONE frame with no temporal tiling and no im2col budget: the
    // widest conv here materialises a few MiB, orders of magnitude under the
    // 256 MiB dispatch cap the decoder needs, so the ring-timeout class this
    // codebase paid for cannot be reached. The cap is still passed rather than
    // hardcoded to 0 so that a future large-image encode inherits it.
    struct ggml_tensor * inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, T, c.out_channels);
    ggml_set_input(inp);

    struct ggml_tensor * x = vae_build_encode(v, ctx, inp,
                                              ltx2_vae_conv3d_dispatch_cap_bytes(), nullptr);
    if (!x) {
        fprintf(stderr, "ltx2_vae_encode_video: the encoder graph failed to build\n");
        ggml_free(ctx);
        return false;
    }
    ggml_set_output(x);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
    ggml_build_forward_expand(gf, x);

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { ggml_free(ctx); return false; }
    ggml_backend_cpu_set_n_threads(backend, v->n_threads);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = alloc && ggml_gallocr_alloc_graph(alloc, gf);
    if (ok) {
        ggml_backend_tensor_set(inp, rgb, 0, (size_t) ggml_nelements(inp) * sizeof(float));
        ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }

    if (ok) {
        const int64_t Wl = W / c.spatial_compression;
        const int64_t Hl = H / c.spatial_compression;
        const int64_t Tl = (T - 1) / c.temporal_compression + 1;
        if (x->ne[0] != Wl || x->ne[1] != Hl || x->ne[2] != Tl || x->ne[3] != c.latent_channels) {
            fprintf(stderr, "ltx2_vae_encode_video: the encoder emitted [%lld,%lld,%lld,%lld] but "
                            "%lldx%lld x %lld frames must give [%lld,%lld,%lld,%d]\n",
                    (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2],
                    (long long) x->ne[3], (long long) W, (long long) H, (long long) T,
                    (long long) Wl, (long long) Hl, (long long) Tl, c.latent_channels);
            ok = false;
        } else {
            // Out in the SAME axis order the decode and the denoise step use:
            // [latent_channels, w, h, t]. The graph ends in [W, H, T, C].
            struct ggml_tensor * lat = ggml_new_tensor_4d(out_ctx, GGML_TYPE_F32,
                                                          c.latent_channels, Wl, Hl, Tl);
            if (!lat) {
                ok = false;
            } else {
                std::vector<float> tmp((size_t) ggml_nelements(x));
                ggml_backend_tensor_get(x, tmp.data(), 0, ggml_nbytes(x));
                float * d = (float *) lat->data;
                for (int64_t ch = 0; ch < c.latent_channels; ch++) {
                    for (int64_t t = 0; t < Tl; t++) {
                        for (int64_t y = 0; y < Hl; y++) {
                            for (int64_t px = 0; px < Wl; px++) {
                                d[(size_t) (((t * Hl + y) * Wl + px) * c.latent_channels + ch)] =
                                    tmp[(size_t) (((ch * Tl + t) * Hl + y) * Wl + px)];
                            }
                        }
                    }
                }
                *out = lat;
            }
        }
    }

    if (alloc)   { ggml_gallocr_free(alloc); }
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

bool ltx2_vae_encode_stages(struct ltx2_vae * v, const float * rgb,
                            int64_t W, int64_t H, int64_t T,
                            bool (*sink)(void * ud, const char * name, const float * data,
                                         int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3),
                            void * ud) {
    if (!v || !rgb || !sink) { return false; }
    const struct ltx2_vae_config & c = v->cfg;
    if (!ltx2_vae_encoder_prepare(v)) { return false; }

    const size_t n_nodes = 16384;
    const size_t g_mem = n_nodes * (ggml_tensor_overhead() + 128) + ggml_graph_overhead_custom(n_nodes, false);
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return false; }

    struct ggml_tensor * inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, T, c.out_channels);
    ggml_set_input(inp);
    std::vector<std::pair<std::string, struct ggml_tensor *>> taps;
    struct ggml_tensor * x = vae_build_encode(v, ctx, inp,
                                              ltx2_vae_conv3d_dispatch_cap_bytes(), &taps);
    if (!x) { ggml_free(ctx); return false; }

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
    // Every tap must be a graph OUTPUT, or the allocator is free to reuse its
    // buffer for a later node and the readback returns another stage's numbers.
    for (auto & tp : taps) { ggml_set_output(tp.second); ggml_build_forward_expand(gf, tp.second); }
    ggml_build_forward_expand(gf, x);

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { ggml_free(ctx); return false; }
    ggml_backend_cpu_set_n_threads(backend, v->n_threads);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = alloc && ggml_gallocr_alloc_graph(alloc, gf);
    if (ok) {
        ggml_backend_tensor_set(inp, rgb, 0, (size_t) ggml_nelements(inp) * sizeof(float));
        ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }
    if (ok) {
        std::vector<float> tmp;
        for (auto & tp : taps) {
            tmp.resize((size_t) ggml_nelements(tp.second));
            ggml_backend_tensor_get(tp.second, tmp.data(), 0, ggml_nbytes(tp.second));
            if (!sink(ud, tp.first.c_str(), tmp.data(), tp.second->ne[0], tp.second->ne[1],
                      tp.second->ne[2], tp.second->ne[3])) { ok = false; break; }
        }
    }
    if (alloc) { ggml_gallocr_free(alloc); }
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

namespace {

// One decoded run of frames in the decoder's own [-1, 1] output range, laid out
// [W, H, T, C] with W fastest -- the layout the conv stack ends in.
struct vae_slab {
    std::vector<float> buf;
    int64_t W = 0, H = 0, T = 0, C = 0;

    float at(int64_t px, int64_t y, int64_t t, int64_t ch) const {
        return buf[(size_t) (((ch * T + t) * H + y) * W + px)];
    }
    float & at(int64_t px, int64_t y, int64_t t, int64_t ch) {
        return buf[(size_t) (((ch * T + t) * H + y) * W + px)];
    }
};

}  // namespace

// The decoder graph for one slab of `Tl` latent frames at latent geometry
// [Wl, Hl], built into `ctx` (no_alloc) and returned as the output tensor;
// `*inp_out` is the input the caller feeds. ONE builder for both the decode
// and the admission estimate, so what the server costs at admission is the
// graph the decode runs, not a model of it. Returns null with `*why` set.
static struct ggml_tensor * vae_build_slab_graph(struct ltx2_vae * v, struct ggml_context * ctx,
                                                 int64_t Wl, int64_t Hl, int64_t Tl,
                                                 size_t im2col_budget,
                                                 struct ggml_tensor ** inp_out,
                                                 const char ** why,
                                                 const vae_conv * conv_in_p,
                                                 const vae_conv * conv_out_p,
                                                 const std::vector<vae_stage> * stages_p) {
    const struct ltx2_vae_config & c = v->cfg;
    *why = nullptr;
    // The weight set: the device-resident one by default, the host copy for
    // the fallback. Same graph either way; only the tensors differ.
    const vae_conv & conv_in  = conv_in_p  ? *conv_in_p  : v->conv_in;
    const vae_conv & conv_out = conv_out_p ? *conv_out_p : v->conv_out;
    const std::vector<vae_stage> & stages = stages_p ? *stages_p : v->stages;

    // The latent arrives as [C, W, H, T]; the conv stack wants [W, H, T, C].
    struct ggml_tensor * inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.latent_channels, Wl, Hl, Tl);
    ggml_set_input(inp);
    struct ggml_tensor * x = ggml_cont(ctx, ggml_permute(ctx, inp, 3, 0, 1, 2));

    x = ltx2_vae_conv3d(ctx, x, conv_in.w, conv_in.b, (int) conv_in.ic, c.causal_decoder, im2col_budget);
    if (!x) { *why = "conv_in failed to build"; return nullptr; }

    for (const vae_stage & st : stages) {
        if (st.is_up) {
            x = ltx2_vae_conv3d(ctx, x, st.conv.w, st.conv.b, (int) st.conv.ic, c.causal_decoder, im2col_budget);
            if (!x) { *why = "an upsample conv failed to build"; return nullptr; }
            x = ltx2_vae_depth_to_space(ctx, x, st.st, st.sh, st.sw);
            if (!x) { *why = "an upsample depth-to-space failed to build"; return nullptr; }
        } else {
            for (const vae_resblock & rb : st.res) {
                struct ggml_tensor * h = ltx2_vae_pixel_norm(ctx, x, c.norm_eps);
                h = ggml_silu(ctx, h);
                h = ltx2_vae_conv3d(ctx, h, rb.c1.w, rb.c1.b, (int) rb.c1.ic, c.causal_decoder, im2col_budget);
                if (!h) { *why = "a res block conv1 failed to build"; return nullptr; }
                h = ltx2_vae_pixel_norm(ctx, h, c.norm_eps);
                h = ggml_silu(ctx, h);
                h = ltx2_vae_conv3d(ctx, h, rb.c2.w, rb.c2.b, (int) rb.c2.ic, c.causal_decoder, im2col_budget);
                if (!h) { *why = "a res block conv2 failed to build"; return nullptr; }
                x = ggml_add(ctx, h, x);
            }
        }
    }

    x = ltx2_vae_pixel_norm(ctx, x, c.norm_eps);
    x = ggml_silu(ctx, x);
    x = ltx2_vae_conv3d(ctx, x, conv_out.w, conv_out.b, (int) conv_out.ic, c.causal_decoder, im2col_budget);
    if (!x) { *why = "conv_out failed to build"; return nullptr; }
    x = ltx2_vae_unpatchify(ctx, x, c.patch_size, c.patch_size_t);
    if (!x) { *why = "unpatchify failed to build"; return nullptr; }
    ggml_set_output(x);
    *inp_out = inp;
    return x;
}

static size_t vae_slab_graph_nodes(void) { return 16384; }

static size_t vae_slab_graph_ctx_bytes(void) {
    return vae_slab_graph_nodes() * (ggml_tensor_overhead() + 128)
         + ggml_graph_overhead_custom(vae_slab_graph_nodes(), false);
}

// Widen the decoder's BF16 originals (still in ctx_w after the device
// migration of ctx_f32) into a host F32 context and wire a parallel set of
// conv structs to them. Idempotent; a few seconds and ~1.5 GiB the first time.
static bool vae_ensure_host_weights(struct ltx2_vae * v) {
    if (v->host_fallback_ready) { return true; }
    std::vector<vae_conv *> src = { &v->conv_in, &v->conv_out };
    for (vae_stage & st : v->stages) {
        if (st.is_up) { src.push_back(&st.conv); }
        for (vae_resblock & rb : st.res) { src.push_back(&rb.c1); src.push_back(&rb.c2); }
    }
    size_t need = 0;
    for (const vae_conv * cv : src) {
        if (cv->w) { need += (size_t) ggml_nelements(cv->w) * sizeof(float) + 256; }
        if (cv->b) { need += (size_t) ggml_nelements(cv->b) * sizeof(float) + 256; }
    }
    struct ggml_init_params ip = { need + src.size() * 2 * ggml_tensor_overhead() + (1u << 20),
                                   nullptr, /*.no_alloc =*/ false };
    v->ctx_f32_host = ggml_init(ip);
    if (!v->ctx_f32_host) { return false; }
    v->conv_in_h  = v->conv_in;
    v->conv_out_h = v->conv_out;
    v->stages_h   = v->stages;
    std::vector<vae_conv *> dst = { &v->conv_in_h, &v->conv_out_h };
    for (vae_stage & st : v->stages_h) {
        if (st.is_up) { dst.push_back(&st.conv); }
        for (vae_resblock & rb : st.res) { dst.push_back(&rb.c1); dst.push_back(&rb.c2); }
    }
    for (vae_conv * cv : dst) {
        for (struct ggml_tensor ** tp : { &cv->w, &cv->b }) {
            if (!*tp) { continue; }
            struct ggml_tensor * orig = ggml_get_tensor(v->ctx_w, ggml_get_name(*tp));
            if (!orig) { ggml_free(v->ctx_f32_host); v->ctx_f32_host = nullptr; return false; }
            struct ggml_tensor * host = nullptr;
            if (!vae_widen_to(v->ctx_f32_host, GGML_TYPE_F32, orig, &host) || !host) {
                ggml_free(v->ctx_f32_host); v->ctx_f32_host = nullptr; return false;
            }
            *tp = host;
        }
    }
    v->host_fallback_ready = true;
    fprintf(stderr, "ltx2_vae_decode_video: host copy of the decoder weights built (%.2f GiB)\n",
            (double) need / (1024.0 * 1024.0 * 1024.0));
    return true;
}

// Decode one contiguous run of `Tl` latent frames. This is the graph that was
// inlined in ltx2_vae_decode_video before temporal tiling existed, lifted out
// verbatim so that the untiled path still runs it EXACTLY once over the whole
// latent -- the tiling loop is the only new caller.
//
// `latent_dn` is [C, Wl, Hl, Tl] contiguous and already in the decoder's space.
static bool vae_decode_slab(struct ltx2_vae * v,
                            const float * latent_dn, int64_t Wl, int64_t Hl, int64_t Tl,
                            vae_slab & out) {
    const struct ltx2_vae_config & c = v->cfg;

    // The device is chosen BEFORE the graph is built, because the conv lowering
    // depends on it: the im2col cap below is the device's own buffer ceiling, and
    // a graph built for the wrong ceiling is either refused (too big) or split
    // for nothing (too small). ltx2_gpu_prepare is idempotent, so this is the
    // same one-time preparation the first slab used to do further down.
    const bool on_device = ltx2_gpu_prepare(v->gpu, v->ctx_f32 ? v->ctx_f32 : v->ctx_w,
                                            v->n_threads, "vae", "video VAE decode");
    const size_t im2col_budget = ltx2_vae_device_im2col_budget(on_device ? v->gpu.gpu : nullptr);

    const size_t n_nodes = vae_slab_graph_nodes();
    const size_t g_mem = vae_slab_graph_ctx_bytes();
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        fprintf(stderr, "ltx2_vae_decode_video: could not allocate the %zu-byte graph context\n", g_mem);
        return false;
    }
    auto bail = [&](const char * why) {
        fprintf(stderr, "ltx2_vae_decode_video: %s\n", why);
        ggml_free(ctx);
        return false;
    };

    struct ggml_tensor * inp = nullptr;
    const char * why = nullptr;
    struct ggml_tensor * x = vae_build_slab_graph(v, ctx, Wl, Hl, Tl, im2col_budget, &inp, &why, nullptr, nullptr, nullptr);
    if (!x) { return bail(why); }

    // ---- compute -----------------------------------------------------------
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
    ggml_build_forward_expand(gf, x);

    const size_t in_bytes = (size_t) (c.latent_channels * Wl * Hl * Tl) * sizeof(float);

    // Shape validation needs x->ne, which the graph fixes at build time, so it
    // is safe to size the readback before either compute path runs.
    bool ok = false;
    bool device_ran = false;
    std::vector<float> gpu_out;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc   = nullptr;

    // ---- the accelerated path ----------------------------------------------
    //
    // Conv3D-heavy and the render's wall-clock long pole. ggml_backend_sched
    // splits the graph so any op the device lacks runs on the CPU rather than
    // failing the decode. THE TEMPORAL TILING IS UNCHANGED: it bounded host RAM
    // before and it bounds VRAM now, for the same reason -- one slab's
    // activations at a time.
    if (on_device) {
        const char * force = getenv("LLAMA_LTX2_VAE_FORCE_HOST_FALLBACK");
        const bool forced = force && force[0] && force[0] != '0';
        if (!forced) {
            gpu_out.resize((size_t) ggml_nelements(x));
            ok = ltx2_gpu_run(v->gpu, gf,
                              { { inp, (const void *) latent_dn } },
                              { { x, (void *) gpu_out.data() } },
                              "vae-decode");
        }
        if (!ok) {
            gpu_out.clear();
            // THE HOST FALLBACK. The device could not run this slab (almost
            // always: could not allocate it -- the denoise succeeded, other
            // residents grew, and cudaMalloc refused the decode buffer). The
            // weights on the device are of no use to a CPU graph, so the BF16
            // originals are widened again on the host, once, and the same
            // slab is decoded there. Slower (the CUDA host measured 44 s per
            // 33-frame slab on 8 CPUs) but the render completes, which is the
            // contract a caller has after minutes of denoising.
            if (!vae_ensure_host_weights(v)) {
                return bail("the accelerated decode failed and the host copy of the decoder "
                            "weights could not be built; set LLAMA_LTX2_CPU_STAGES=vae to "
                            "run this stage host-side from the start");
            }
            v->host_fallback_runs++;
            fprintf(stderr, "ltx2_vae_decode_video: %s; decoding this slab on the CPU with the "
                            "host copy of the weights (fallback run %d)\n",
                    forced ? "LLAMA_LTX2_VAE_FORCE_HOST_FALLBACK is set"
                           : "the accelerated decode could not run",
                    v->host_fallback_runs);
            ggml_free(ctx);
            ctx = ggml_init(gp);
            if (!ctx) { return false; }
            inp = nullptr; why = nullptr;
            x = vae_build_slab_graph(v, ctx, Wl, Hl, Tl, /*im2col_budget=*/ 0, &inp, &why,
                                     &v->conv_in_h, &v->conv_out_h, &v->stages_h);
            if (!x) { return bail(why); }
            gf = ggml_new_graph_custom(ctx, n_nodes, false);
            ggml_build_forward_expand(gf, x);
            device_ran = false;
        } else {
            device_ran = true;
        }
    }

    // ---- the CPU path (what runs when no GPU was prepared) -----------------
    if (!device_ran) {
        backend = ggml_backend_cpu_init();
        if (!backend) { return bail("no CPU backend"); }
        ggml_backend_cpu_set_n_threads(backend, v->n_threads);

        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (alloc) { ggml_gallocr_free(alloc); }
            ggml_backend_free(backend);
            return bail("graph allocation failed");
        }
        v->last_slab_bytes = ggml_gallocr_get_buffer_size(alloc, 0);
        ggml_backend_tensor_set(inp, latent_dn, 0, in_bytes);
        ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }

    if (ok) {
        out.W = x->ne[0]; out.H = x->ne[1]; out.T = x->ne[2]; out.C = x->ne[3];
        if (out.C != c.out_channels) {
            fprintf(stderr, "ltx2_vae_decode_video: decoder emitted %lld channels, expected %d\n",
                    (long long) out.C, c.out_channels);
            ok = false;
        } else if (out.W != Wl * c.spatial_compression || out.H != Hl * c.spatial_compression) {
            fprintf(stderr, "ltx2_vae_decode_video: decoder emitted %lldx%lld, expected %lldx%lld "
                            "for spatial_compression %d\n",
                    (long long) out.W, (long long) out.H,
                    (long long) (Wl * c.spatial_compression),
                    (long long) (Hl * c.spatial_compression), c.spatial_compression);
            ok = false;
        }
        if (ok) {
            if (!gpu_out.empty()) {
                // Already read back inside ltx2_gpu_run -- sched's buffers are
                // gone and x->data dangles.
                out.buf = std::move(gpu_out);
            } else {
                out.buf.resize((size_t) ggml_nelements(x));
                ggml_backend_tensor_get(x, out.buf.data(), 0, ggml_nbytes(x));
            }
        }
    }

    if (alloc)   { ggml_gallocr_free(alloc); }
    if (backend) { ggml_backend_free(backend); }
    ggml_free(ctx);
    return ok;
}

// The reference's `blend_t` cross-fade weights, but reading `a` from an EXPLICIT
// offset rather than from its end.
//
// WHY NOT `a`'s LAST `blend` FRAMES, WHICH IS WHAT THE REFERENCE DOES. The two
// slabs overlap at a known place, and it is not the end of `a`. A tile starting
// at latent `i` decodes to local frames whose index `p` is global frame
// `Tc*i + p` -- measured, not assumed: decoding latent [3,8), [6,11) and [9,14)
// standalone and cross-correlating each against the untiled decode puts the best
// shift at exactly 0 (0.52 against 3.69 at +/-1), so the mapping is exact and the
// non-causal replicate padding contributes no shift at all.
//
// So tile k (at latent k*stride_lat) covers globals [k*stride_smp, ...], and its
// local [0, blend) is the same wall-clock instant as tile k-1's local
// [stride_smp, stride_smp + blend). That is `a_off = stride_smp`, which is NOT
// `a.T - blend`: a full tile has `min_smp + 1` frames, so its last `blend` frames
// start at `stride_smp + 1` -- one frame late. Taking them is what put the whole
// tiled clip 2 frames behind the untiled one (see the I1 note in
// ltx2_vae_decode_video).
static void vae_blend_t(const vae_slab & a, int64_t a_off, vae_slab & b, int64_t blend) {
    if (a_off < 0) { return; }
    blend = std::min(blend, b.T);
    blend = std::min(blend, a.T - a_off);
    if (blend <= 0) { return; }
    for (int64_t x = 0; x < blend; x++) {
        const float wb = (float) x / (float) blend;
        const float wa = 1.0f - wb;
        for (int64_t ch = 0; ch < b.C; ch++) {
            for (int64_t y = 0; y < b.H; y++) {
                for (int64_t px = 0; px < b.W; px++) {
                    b.at(px, y, x, ch) = a.at(px, y, a_off + x, ch) * wa
                                       + b.at(px, y, x,        ch) * wb;
                }
            }
        }
    }
}

bool ltx2_vae_decode_video(struct ltx2_vae * v, struct ggml_tensor * latent,
                           struct llama_video ** out) {
    if (!v || !latent || !out) {
        fprintf(stderr, "ltx2_vae_decode_video: vae, latent and out are all required\n");
        return false;
    }
    *out = nullptr;
    const struct ltx2_vae_config & c = v->cfg;

    if (latent->type != GGML_TYPE_F32 || !ggml_is_contiguous(latent)) {
        fprintf(stderr, "ltx2_vae_decode_video: the latent must be contiguous F32\n");
        return false;
    }
    if (latent->ne[0] != c.latent_channels) {
        fprintf(stderr, "ltx2_vae_decode_video: the latent must be [latent_channels=%d, w, h, t], "
                        "got ne[0]=%lld\n", c.latent_channels, (long long) latent->ne[0]);
        return false;
    }
    const int64_t Wl = latent->ne[1], Hl = latent->ne[2], Tl = latent->ne[3];
    if (Wl < 1 || Hl < 1 || Tl < 1) {
        fprintf(stderr, "ltx2_vae_decode_video: degenerate latent [%lld,%lld,%lld]\n",
                (long long) Wl, (long long) Hl, (long long) Tl);
        return false;
    }

    // Both preconditions are reported before returning, so neither can mask the
    // other -- either in a diagnostic or in a test.
    const int missing = ltx2_vae_missing_preconditions(v);
    if (missing & LTX2_VAE_NEEDS_LATENT_SPACE) {
        fprintf(stderr, "ltx2_vae_decode_video: the latent space was never declared. Call "
                        "ltx2_vae_set_latent_space with LTX2_LATENT_NORMALIZED (a z ~ N(0,1) "
                        "latent, which this decode will un-normalise for you) or "
                        "LTX2_LATENT_DENORMALIZED (already `z*std + mean`). There is no default "
                        "because getting it wrong is invisible: a still-normalised latent decodes "
                        "to frames with per-frame stddev around 75-91, passing both the "
                        "non-degeneracy floor (8.0) and the frozen-frame floor (1.0).\n");
    }
    if (missing & LTX2_VAE_NEEDS_FPS) {
        fprintf(stderr, "ltx2_vae_decode_video: no frame rate. Call ltx2_vae_set_fps. No shipped "
                        "config carries one -- not the DiT `config`, not either video VAE's "
                        "metadata -- so this cannot be derived, and a zero `fps` on a "
                        "llama_video would travel silently all the way to a muxer.\n");
    }
    if (missing) { return false; }

    // Materialise the latent in the decoder's own space.
    std::vector<float> latent_dn((size_t) ggml_nelements(latent));
    memcpy(latent_dn.data(), latent->data, ggml_nbytes(latent));
    if (v->latent_space == LTX2_LATENT_NORMALIZED) {
        for (size_t i = 0; i < latent_dn.size(); i++) {
            const int ch = (int) (i % (size_t) c.latent_channels);
            latent_dn[i] = latent_dn[i] * v->latent_std[ch] + v->latent_mean[ch];
        }
    }

    // SECOND NET, because the declaration above is only as good as the caller.
    // The two hypotheses are far apart in scale: a decoder-space latent has RMS
    // ~= sqrt(mean(mean_c^2 + std_c^2)) ~= 0.2 from this checkpoint's own
    // per_channel_statistics, while a normalised one has RMS ~= 1. Refuse when
    // what we are about to decode sits closer (in log scale, with a 1.2x slack)
    // to the normalised hypothesis than to the decoder-space one -- i.e. only
    // when the declaration is contradicted by a factor of several, never on a
    // merely unusual generation.
    {
        double e2 = 0.0;
        for (int i = 0; i < c.latent_channels; i++) {
            e2 += (double) v->latent_mean[i] * v->latent_mean[i]
                + (double) v->latent_std[i]  * v->latent_std[i];
        }
        const double expect_dn = sqrt(e2 / (double) c.latent_channels);
        const double expect_n  = 1.0;
        double s2 = 0.0;
        for (float f : latent_dn) { s2 += (double) f * f; }
        const double rms = sqrt(s2 / (double) latent_dn.size());
        const double cut = sqrt(expect_dn * expect_n * 1.2);
        if (rms > cut) {
            fprintf(stderr, "ltx2_vae_decode_video: this latent has RMS %.4f, but a latent in the "
                            "decoder's space should be near %.4f (from per_channel_statistics); "
                            "%.4f is closer to the ~1.0 of a still-NORMALISED latent. Either the "
                            "un-normalisation `z*std + mean` was skipped, or "
                            "ltx2_vae_set_latent_space was told the wrong thing. Refusing rather "
                            "than decoding a plausible-looking wrong video.\n",
                    rms, expect_dn, rms);
            return false;
        }
    }

    // ---- decode, tiled in time when the clip is longer than one tile -------
    //
    // The two paths are ONE call apart: `vae_decode_slab` is the same graph in
    // both, and the untiled branch runs it once over the whole latent, which is
    // literally what this function did before tiling existed. See
    // ltx2_vae_set_temporal_tiling in the header for the scheme and its
    // provenance (diffusers 0.40 `_temporal_tiled_decode`).
    const int     Tc          = c.temporal_compression;
    const int64_t n_sample    = (Tl - 1) * Tc + 1;
    const bool    tiled       = ltx2_vae_would_tile(v, Tl);
    const int64_t min_lat     = tiled ? v->tile_t_min    / Tc : Tl;
    const int64_t stride_lat  = tiled ? v->tile_t_stride / Tc : Tl;
    const int64_t stride_smp  = tiled ? v->tile_t_stride      : n_sample;
    const int64_t blend_smp   = tiled ? (v->tile_t_min - v->tile_t_stride) : 0;
    const size_t  lat_stride  = (size_t) c.latent_channels * Wl * Hl;   // one latent frame

    if (tiled) {
        // The per-tile figure is the allocator's own answer for this geometry
        // (the same number the server admitted the request against), not the
        // old "3 GiB per latent frame" rule of thumb, which was 768x512-only.
        size_t tile_bytes = 0;
        ltx2_vae_decode_slab_bytes(v, Wl, Hl, min_lat + 1, &tile_bytes);
        fprintf(stderr, "ltx2_vae_decode_video: %lld output frames is past the %d-frame "
                        "single-pass threshold; decoding in %d temporal tiles of %lld latent "
                        "frames (%lld output frames, %.2f GiB each), stride %lld latent frames, "
                        "cross-fading %lld output frames at each join\n",
                (long long) n_sample, v->tile_t_engage,
                ltx2_vae_temporal_tile_count(v, Tl), (long long) (min_lat + 1),
                (long long) (min_lat * Tc + 1), (double) tile_bytes / (1024.0 * 1024.0 * 1024.0),
                (long long) stride_lat, (long long) blend_smp);
    }

    // Frames are emitted tile by tile and converted to RGB8 immediately. The
    // float slab for a WHOLE 60-second clip would be ~6.8 GB at 768x512; that
    // is the memory this whole exercise exists to not spend, so nothing here
    // ever holds more than two tiles' worth.
    std::vector<struct llama_image> frames;
    frames.reserve((size_t) n_sample);
    bool ok = true;
    int64_t Wo = 0, Ho = 0, Co = 0;

    auto emit = [&](const vae_slab & s, int64_t t0, int64_t t1) {
        const size_t plane = (size_t) s.W * s.H;
        for (int64_t t = t0; t < t1 && ok; t++) {
            if ((int64_t) frames.size() >= n_sample) { break; }
            struct llama_image im = {};
            im.width    = (int) s.W;
            im.height   = (int) s.H;
            im.channels = (int) s.C;
            im.format   = LLAMA_PIXEL_FORMAT_RGB;
            im.data     = (unsigned char *) malloc(plane * (size_t) s.C);
            if (!im.data) { ok = false; break; }
            for (int64_t y = 0; y < s.H; y++) {
                for (int64_t px = 0; px < s.W; px++) {
                    for (int64_t ch = 0; ch < s.C; ch++) {
                        float u = s.at(px, y, t, ch) * 0.5f + 0.5f;
                        if (u < 0.0f) { u = 0.0f; }
                        if (u > 1.0f) { u = 1.0f; }
                        im.data[(size_t) ((y * s.W + px) * s.C + ch)] =
                            (unsigned char) (u * 255.0f + 0.5f);
                    }
                }
            }
            frames.push_back(im);
        }
    };

    // Per-tile accounting, always on. The decode's cost was previously one
    // number for the whole stage, so "60 tiles at 0.9 s each" and "one 54 s
    // graph" were indistinguishable -- and so was any per-tile fixed overhead,
    // which is what a tiled loop is most likely to be wasting time on.
    // `t_slab` is the graph (build + upload + compute + readback); `t_host` is
    // everything this loop does between graphs (cross-fade and RGB8 conversion).
    double t_slab_s = 0.0, t_host_s = 0.0;
    int    n_slabs  = 0;
    const auto vae_t0 = std::chrono::steady_clock::now();

    vae_slab prev;
    for (int64_t i = 0, tile_ix = 0; i < Tl && ok; i += stride_lat, tile_ix++) {
        const auto tile_t0 = std::chrono::steady_clock::now();
        // The reference takes `z[i : i + min_lat + 1]` -- min_lat+1 latent
        // frames, so the decode covers Tc*min_lat + 1 sample frames and the
        // ONE-frame overlap with the next tile is what the trailing-frame drop
        // below removes.
        const int64_t t0 = i;
        const int64_t t1 = std::min(Tl, i + min_lat + 1);
        vae_slab cur;
        const bool slab_ok = vae_decode_slab(v, latent_dn.data() + t0 * lat_stride, Wl, Hl, t1 - t0, cur);
        const auto tile_t1 = std::chrono::steady_clock::now();
        t_slab_s += std::chrono::duration<double>(tile_t1 - tile_t0).count();
        n_slabs++;
        if (!slab_ok) {
            ok = false;
            break;
        }
        if (tiled) {
            fprintf(stderr, "ltx2_vae_decode_video: tile %d/%d: latent [%lld, %lld) -> %lld frames\n",
                    (int) tile_ix + 1, ltx2_vae_temporal_tile_count(v, Tl),
                    (long long) t0, (long long) t1, (long long) cur.T);
        }
        if (Wo == 0) { Wo = cur.W; Ho = cur.H; Co = cur.C; }

        // EVERY TILE CONTRIBUTES EXACTLY `stride_smp` FRAMES, INCLUDING THE
        // FIRST, and each is placed at `tile_ix * stride_smp`. That is forced by
        // the mapping local `p` -> global `Tc*i + p` (see vae_blend_t): tile k
        // sits at latent `k*stride_lat`, so its local 0 IS global
        // `k*stride_smp`, and the frames simply concatenate.
        //
        // THE REFERENCE DOES NOT DO THIS, AND IT IS THE I1 BUG. It emits
        // `stride + 1` frames from the first tile and `stride` from each later
        // one, so tile k lands at output position `k*stride + 1` while its
        // content belongs at `k*stride`. Combined with `blend_t` reading `a`'s
        // last `blend` frames (one late, see above), the shipped clip ran
        // 2 frames behind the untiled decode from the first seam onward --
        // constant, non-accumulating, and invisible to a seam-step metric
        // because a uniform delay has no step in it.
        //
        // The reference's `decoded[:-1]` trailing-frame drop goes with it: it
        // existed to make ITS lengths line up with ITS off-by-one, and with the
        // placement corrected the full tile is what the next tile's cross-fade
        // has to read from.
        if (tile_ix > 0) {
            vae_blend_t(prev, stride_smp, cur, blend_smp);
        }
        // THE LAST TILE EMITS EVERYTHING IT HAS, and the loop stops there.
        //
        // Every other tile contributes exactly `stride_smp` frames because the
        // next one covers what follows. The last one has no successor, so
        // capping it at `stride_smp` left the clip one frame short -- and the
        // loop then ran ONE MORE TILE over the single remaining latent frame to
        // make it up. A tile is now `last` when the NEXT one would have fewer
        // than two latent frames, and a last tile emits its whole slab. On a
        // 1441-frame clip that drops the 61st tile entirely and hands frame
        // 1440 back decoded with full temporal context instead of from a single
        // context-free latent frame -- one fewer decode, and a better frame.
        //
        // WHAT THIS DID *NOT* FIX, recorded so nobody re-chases it. This change
        // was made believing the degenerate tile caused the CUDA abort that
        // killed the first 60-second render, because the failure followed the
        // `tile 61/61 ... 1 frames` log line. It did not. That line is printed
        // AFTER the slab has already decoded, so it was never evidence about
        // the tile; with the tile gone the next render died in the same place,
        // after `tile 60/60 ... 25 frames`, i.e. after the video decode had
        // finished entirely. The failing CONCAT is in the AUDIO chain, where
        // aud_upsample_2x puts mel-frames x channels on ggml-cuda's grid.z and
        // overflows the 65535 cap at long clip lengths -- see
        // aud_cuda_concat_would_break in llama-ltx2-audio.cpp, which is the
        // actual fix. This loop change stands on its own arithmetic and on
        // test_decode_video_tiled; it is not a CUDA fix.
        const int64_t next = i + stride_lat;
        const bool last_tile = (next >= Tl) || (Tl - next < 2);
        emit(cur, 0, last_tile ? cur.T : std::min(cur.T, stride_smp));
        prev = std::move(cur);
        t_host_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tile_t1).count();
        if (last_tile) { break; }
        if ((int64_t) frames.size() >= n_sample) { break; }
    }

    {
        const double t_all = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - vae_t0).count();
        fprintf(stderr, "ltx2_vae_decode_video: %d slab%s in %.2f s: graph %.2f s (%.2f s each), "
                        "host blend+RGB8 %.2f s, other %.2f s\n",
                n_slabs, n_slabs == 1 ? "" : "s", t_all, t_slab_s,
                n_slabs ? t_slab_s / n_slabs : 0.0, t_host_s,
                t_all - t_slab_s - t_host_s);
    }

    if (ok && (int64_t) frames.size() != n_sample) {
        fprintf(stderr, "ltx2_vae_decode_video: the tiling loop emitted %lld frames but %lld latent "
                        "frames decode to %lld. The tile arithmetic and the frame count disagree, "
                        "which would ship a clip of the wrong length.\n",
                (long long) frames.size(), (long long) Tl, (long long) n_sample);
        ok = false;
    }

    struct llama_video * vid = nullptr;
    if (ok) {
        vid = (struct llama_video *) calloc(1, sizeof(struct llama_video));
        struct llama_image * fr =
            (struct llama_image *) calloc(frames.size(), sizeof(struct llama_image));
        if (!vid || !fr) {
            free(vid); free(fr);
            vid = nullptr;
            ok = false;
        } else {
            vid->num_frames = (int) frames.size();
            vid->width      = (int) Wo;
            vid->height     = (int) Ho;
            vid->fps        = v->fps;   // required up front; never 0 here
            vid->frames     = fr;
            for (size_t k = 0; k < frames.size(); k++) { fr[k] = frames[k]; }
            frames.clear();
        }
    }
    if (!ok) {
        for (struct llama_image & im : frames) { free(im.data); }
        return false;
    }
    (void) Co;
    *out = vid;
    return true;
}

void ltx2_free_video(struct llama_video * video) {
    if (!video) { return; }
    if (video->frames) {
        for (int i = 0; i < video->num_frames; i++) {
            free(video->frames[i].data);
        }
        free(video->frames);
    }
    free(video);
}
